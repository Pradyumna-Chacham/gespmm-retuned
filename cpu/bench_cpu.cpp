// CPU benchmark driver: validate, then time, SpMM variants on one matrix. Same matrices, same B,
// same validator and same CSV schema as bench_gpu, so GPU and CPU rows line up.
//
//   bench_cpu --matrix f.csrbin --out results.csv [options]
//
// Options
//   --N 16,32,...        feature widths (default 128,256,512)
//   --variants LIST      comma-separated labels (spmm_cpu.hpp) or groups (default: default)
//                          default  serial, omp:static:0, omp:dynamic:64, omp:guided:0, merge, omp:dynamic:64+pk0, merge+pk0, mkl
//                                   (pk4 is the default; the +pk0 rows are the old per-row path)
//                          sched    omp with static:0, static:64, dynamic:16, dynamic:64, dynamic:256, guided:0
//                          blocked  blk{16,32,64,128}:static:0 and blk{16,32,64,128}:dynamic:64 (only NB < N)
//                          simd     omp:dynamic:64 at AVX2 (@256) and scalar (@0)
//                          o1 / o3 / o4 / o6  one optimisation of docs/review/CPU_O_SPEC.md against its bases
//                                   (omp:dynamic:64, merge) in one process, plus mkl: o1 = +nt / +ntauto, o3 = +pf<d>[t0|t1],
//                                   o4 = +kpauto / +kp<P>, o6 = +bf16 (with bf16-rounded reference, see below)
//                          ogroup   the union of o1, o3, o4, o6
//                          mklopts  mkl, mkl+col, mkl+mem0, mkl+mem1, mkl+ord, mkl+h0, mkl+h10000, mkl+col+ord (C3)
//   --threads LIST       OpenMP thread counts (default: all cores); serial always runs once, 1 thread
//   --warmup W           warm-up runs (default 3; 1 when a single run takes > 1 s)
//   --reps R             max timed reps (default 10); fewer when slow: clamp(target_s / t_rep, 3, R).
//                        A rep is enough back-to-back calls to last >= 5 ms (iters column); time = rep / iters
//   --target-s S         time budget per variant for choosing the rep count (default 2)
//   --exp ID  --skip-existing
//   --perf-iters K       profiling mode (for `perf stat`): one variant, one N, one thread count; load, build B,
//                        mkl_prepare / aocl_prepare if mkl / aocl, one warm-up call, then exactly K calls. No validation, no CSV
//                        (--out not needed). Prints `perf_iters K variant N nnz`.
//
// +bf16 labels are validated against a reference built from the bf16-rounded B, with the tolerance widened by
// 1.5e-3 * sum|a*b| on top of the fp32 bound. +kp / +bf16 preprocessing (panel CSRs, bf16 copy of B) is timed outside the
// timed loop and reported in preprocess_ms. C is 64-byte aligned (so +nt can stream); that holds for every variant.
//
// Protocol per (variant, threads, N): C poisoned with NaN, 1 run (t_first_ms) validated against the
// double-precision reference (failing variants get status=wrong and are not timed), warm-up, then
// timed reps (omp_get_wtime around `iters` calls, >= 5 ms). Per-thread work time of a rep's last
// call gives `imbalance` (max/mean, median over the reps).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>
#ifdef GESPMM_HAVE_MKL
#include <mkl.h>
#endif

#include "bench_common.hpp"
#include "csr.hpp"
#include "features.hpp"
#include "reference.hpp"
#include "rng.hpp"
#include "spmm_cpu.hpp"

#ifndef GESPMM_CPU_MARCH
#define GESPMM_CPU_MARCH "unknown"
#endif

using namespace gespmm;
using cpu::Algo;
using cpu::CpuConfig;

namespace {

constexpr double kMinRepS = 0.005;  // shortest timed rep (seconds)
constexpr double kBf16RelExtra = 1.5e-3;  // +bf16: extra tolerance, times sum|a*b| (same idea as the GPU's fp16 gate)

struct Options {
  std::string matrix, out, variants = "default", exp = "adhoc";
  std::vector<int> Ns = {128, 256, 512};
  std::vector<int> threads;
  int warmup = 3, reps = 10;
  double target_s = 2.0;
  bool skip_existing = false;
  int perf_iters = -1;  // >= 0: profiling mode
};

// 64-byte aligned float buffer (so +nt streaming stores apply to whole rows when N % 16 == 0).
struct AlignedBuf {
  float* p = nullptr;
  explicit AlignedBuf(size_t n) {
    void* q = nullptr;
    if (posix_memalign(&q, 64, std::max<size_t>(n * sizeof(float), 64)) != 0) throw std::bad_alloc();
    p = static_cast<float*>(q);
  }
  ~AlignedBuf() { std::free(p); }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  float* get() const { return p; }
};

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
    if (!t.empty()) out.push_back(t);
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

std::vector<CpuConfig> expand(const std::string& spec) {
  std::vector<std::string> labels;
  for (const auto& t : split(spec)) {
    if (t == "default") {
      for (const char* l : {"serial", "omp:static:0", "omp:dynamic:64", "omp:guided:0", "merge", "omp:dynamic:64+pk0",
                           "merge+pk0", "mkl"}) labels.push_back(l);
    } else if (t == "sched") {
      for (const char* l : {"omp:static:0", "omp:static:64", "omp:dynamic:16", "omp:dynamic:64", "omp:dynamic:256",
                            "omp:guided:0"})
        labels.push_back(l);
    } else if (t == "blocked") {
      for (int nb : {16, 32, 64, 128}) {
        labels.push_back("blk" + std::to_string(nb) + ":static:0");
        labels.push_back("blk" + std::to_string(nb) + ":dynamic:64");
      }
    } else if (t == "simd") {
      labels.push_back("omp:dynamic:64@256");
      labels.push_back("omp:dynamic:64@0");
    } else if (t == "o1" || t == "o3" || t == "o4" || t == "o6" || t == "ogroup") {
      for (const char* base : {"omp:dynamic:64", "merge"}) {
        auto add = [&](const std::string& sfx) { labels.push_back(std::string(base) + sfx); };
        add("");
        if (t == "o1" || t == "ogroup") for (const char* x : {"+nt", "+nt0"}) add(x);  // the base label is +ntauto since D-206
        if (t == "o3" || t == "ogroup")
          for (int d : {8, 16, 32})
            for (const char* lvl : {"", "t1", "t0"}) add("+pf" + std::to_string(d) + lvl);
        if ((t == "o4" || t == "ogroup") && std::string(base) != "merge")  // +kp is omp:* only
          for (const char* x : {"+kpauto", "+kp2048", "+kp8192", "+kp32768"}) add(x);
        if (t == "o6" || t == "ogroup") add("+bf16");
        if (t == "o6" || t == "ogroup") add("+nt+bf16");
      }
      labels.push_back("mkl");
    } else if (t == "mklopts") {
      for (const char* l : {"mkl", "mkl+col", "mkl+mem0", "mkl+mem1", "mkl+ord", "mkl+h0", "mkl+h10000", "mkl+col+ord"})
        labels.push_back(l);
    } else {
      labels.push_back(t);
    }
  }
  std::vector<CpuConfig> out;
  std::set<std::string> seen;
  for (const auto& l : labels) {
    CpuConfig c = cpu::parse_cpu_config(l);
    if (c.algo == Algo::Mkl && !cpu::mkl_available()) {
      std::fprintf(stderr, "bench_cpu: MKL not compiled in, dropping 'mkl'\n");
      continue;
    }
    if (c.algo == Algo::Aocl && !cpu::aocl_available()) {
      std::fprintf(stderr, "bench_cpu: AOCL-Sparse not compiled in, dropping 'aocl'\n");
      continue;
    }
    if (seen.insert(c.label()).second) out.push_back(c);
  }
  return out;
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int a = 1; a < argc; ++a) {
    auto val = [&]() -> std::string {
      if (a + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[a]);
      return argv[++a];
    };
    std::string k = argv[a];
    if (k == "--matrix") o.matrix = val();
    else if (k == "--out") o.out = val();
    else if (k == "--N") {
      o.Ns.clear();
      for (const auto& s : split(val())) o.Ns.push_back(std::atoi(s.c_str()));
    } else if (k == "--variants") o.variants = val();
    else if (k == "--threads") {
      for (const auto& s : split(val())) o.threads.push_back(std::atoi(s.c_str()));
    } else if (k == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (k == "--reps") o.reps = std::atoi(val().c_str());
    else if (k == "--target-s") o.target_s = std::atof(val().c_str());
    else if (k == "--exp") o.exp = val();
    else if (k == "--skip-existing") o.skip_existing = true;
    else if (k == "--perf-iters") o.perf_iters = std::atoi(val().c_str());
    else throw std::runtime_error("unknown option " + k);
  }
  if (o.matrix.empty() || (o.out.empty() && o.perf_iters < 0))
    throw std::runtime_error("--matrix and --out are required");
  if (o.threads.empty()) o.threads.push_back(omp_get_num_procs());
  return o;
}

std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("model name", 0) == 0) {
      size_t c = line.find(':');
      std::string m = c == std::string::npos ? line : line.substr(c + 2);
      for (auto& ch : m)
        if (ch == ',') ch = ' ';
      return m;
    }
#ifdef __APPLE__
  return "Apple CPU";
#else
  return "unknown CPU";
#endif
}

void write_meta(const Options& o, const std::string& matrix, const std::string& run_id, const std::string& model) {
  FILE* f = std::fopen((o.out + ".meta.jsonl").c_str(), "w");
  if (!f) return;
  const char* env[] = {"OMP_PROC_BIND", "OMP_PLACES", "MKL_THREADING_LAYER", "MKL_ENABLE_INSTRUCTIONS"};
  std::string omp;
  for (const char* e : env) omp += std::string(",\"") + e + "\":\"" + (std::getenv(e) ? std::getenv(e) : "") + "\"";
  std::string mkl = "none";
#ifdef GESPMM_HAVE_MKL
  char buf[256];
  mkl_get_version_string(buf, sizeof buf);
  mkl = buf;
  // C1: the code path MKL's dispatcher picked on this CPU (MKL_CBWR_* branch; 10 = AVX2, 12 = AVX512, 14 = AVX512_E1)
  omp += ",\"mkl_auto_branch\":" + std::to_string(mkl_cbwr_get_auto_branch());
#endif
  std::fprintf(f,
               "{\"ts\":\"%s\",\"run_id\":\"%s\",\"exp_id\":\"%s\",\"git_commit\":\"%s\",\"host\":\"%s\","
               "\"slurm_job\":\"%s\",\"slurm_task\":\"%s\",\"matrix\":\"%s\",\"cpu\":\"%s\",\"procs\":%d,"
               "\"compiler\":\"%s\",\"march\":\"%s\",\"mkl\":\"%s\",\"aocl\":\"%s\",\"reps\":%d,\"target_s\":%g%s}\n",
               now_iso().c_str(), run_id.c_str(), o.exp.c_str(), git_commit(), hostname().c_str(),
               std::getenv("SLURM_ARRAY_JOB_ID") ? std::getenv("SLURM_ARRAY_JOB_ID") : "",
               std::getenv("SLURM_ARRAY_TASK_ID") ? std::getenv("SLURM_ARRAY_TASK_ID") : "", matrix.c_str(),
               model.c_str(), omp_get_num_procs(), __VERSION__, GESPMM_CPU_MARCH, mkl.c_str(), cpu::aocl_version(), o.reps, o.target_s,
               omp.c_str());
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  std::vector<CpuConfig> configs;
  try {
    o = parse_args(argc, argv);
    configs = expand(o.variants);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_cpu: %s\n", e.what());
    return 2;
  }
  if (o.perf_iters >= 0) {
    if (configs.size() != 1 || o.Ns.size() != 1) {
      std::fprintf(stderr, "bench_cpu: --perf-iters needs exactly one variant and one N\n");
      return 2;
    }
    Csr A;
    try {
      A = load_csrbin(o.matrix);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "bench_cpu: %s\n", e.what());
      return 2;
    }
    const CpuConfig& c = configs[0];
    const int N = o.Ns[0];
    omp_set_num_threads(c.algo == Algo::Serial ? 1 : o.threads[0]);
    const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
    AlignedBuf C(size_t(A.M) * N);
    std::vector<double> busy(size_t(std::max(o.threads[0], omp_get_num_procs())), 0.0);
    {
      double pre = 0;
      if (!cpu::opt_prepare(A, B.data(), N, c, &pre)) {
        std::fprintf(stderr, "bench_cpu: opt_prepare failed\n");
        return 2;
      }
    }
    if (c.algo == Algo::Mkl) {
      double pre = 0;
      if (!cpu::mkl_prepare(A, N, &pre, c, B.data())) {
        std::fprintf(stderr, "bench_cpu: mkl_prepare failed\n");
        return 2;
      }
    }
    if (c.algo == Algo::Aocl) {
      double pre = 0;
      if (!cpu::aocl_prepare(A, N, &pre)) {
        std::fprintf(stderr, "bench_cpu: aocl_prepare failed\n");
        return 2;
      }
    }
    cpu::run_config(c, A, B.data(), C.get(), N, busy.data());  // warm-up
    for (int i = 0; i < o.perf_iters; ++i) cpu::run_config(c, A, B.data(), C.get(), N, busy.data());
    if (c.algo == Algo::Mkl) cpu::mkl_release();
    if (c.algo == Algo::Aocl) cpu::aocl_release();
    cpu::opt_release();
    std::printf("perf_iters %d %s %d %lld\n", o.perf_iters, c.label().c_str(), N, (long long)A.nnz);
    return 0;
  }
  if (o.skip_existing && is_done(o.out)) {
    std::fprintf(stderr, "bench_cpu: %s already done, skipping\n", o.out.c_str());
    return 0;
  }
  Csr A;
  try {
    A = load_csrbin(o.matrix);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_cpu: %s\n", e.what());
    return 2;
  }
  const std::string name = matrix_name(o.matrix), model = cpu_model(), run_id = make_run_id();
  const Features feat = compute_features(A);
  std::fprintf(stderr, "== %s on %s (%d procs): M=%d K=%d nnz=%lld mean_deg=%.2f cov=%.2f (commit %s)\n",
               name.c_str(), model.c_str(), omp_get_num_procs(), A.M, A.K, (long long)A.nnz, feat.mean_deg, feat.cov,
               git_commit());
  std::remove(done_path(o.out).c_str());
  write_meta(o, name, run_id, model);
  CsvWriter csv(o.out, model, name, feat, run_id, o.exp, /*truncate=*/true);
  int wrong = 0;
  const int max_threads = *std::max_element(o.threads.begin(), o.threads.end());
  std::vector<double> busy(size_t(std::max(max_threads, omp_get_num_procs())), 0.0);

  for (int N : o.Ns) {
    const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
    AlignedBuf C(size_t(A.M) * N);
    const CheckRows cr = select_check_rows(A, N);
    const ReferenceCache cache(A, B.data(), N, cr);  // once per N, reused by every config
    // +bf16 configs are checked against B rounded to bf16 (built on first use): the kernel's only error left is fp32 rounding
    std::vector<float> B_bf;
    std::unique_ptr<ReferenceCache> cache_bf;
    bool serial_done = false;

    for (int T : o.threads) {
      for (const CpuConfig& c : configs) {
        if (c.algo == Algo::Serial && serial_done) continue;
        if (c.algo == Algo::Blocked && c.nb >= N) continue;  // one block = plain omp
        const int threads = c.algo == Algo::Serial ? 1 : T;
        omp_set_num_threads(threads);

        ResultRow r;
        r.backend = "cpu";
        r.N = N;
        r.variant = c.label();
        r.kernel = c.algo == Algo::Serial ? "serial" : c.algo == Algo::OmpRows ? "omp" : c.algo == Algo::Blocked ? "blocked"
                 : c.algo == Algo::Merge ? "merge" : c.algo == Algo::Aocl ? "aocl" : "mkl";
        if (c.algo == Algo::OmpRows || c.algo == Algo::Blocked) {
          r.sched = c.sched;
          r.chunk = c.chunk;
        }
        if (c.algo == Algo::Blocked) r.nb = c.nb;
        r.threads = threads;
        r.simd = (c.algo == Algo::Mkl || c.algo == Algo::Aocl) ? -1 : c.simd;
        r.timing_mode = "wall";

        if (c.algo == Algo::Mkl) {
          double pre = 0;
          if (!cpu::mkl_prepare(A, N, &pre, c, B.data())) {
            r.status = "unsupported";
            csv.write(r);
            continue;
          }
          r.preprocess_ms = pre;
        }
        if (c.algo == Algo::Aocl) {
          double pre = 0;
          if (!cpu::aocl_prepare(A, N, &pre)) {
            r.status = "unsupported";
            csv.write(r);
            continue;
          }
          r.preprocess_ms = pre;
        }

        if (c.kp > 0 || c.kp_auto || c.bf16) {  // O4 / O6 preprocessing, outside the timer, reported as preprocess_ms
          double pre = 0;
          if (!cpu::opt_prepare(A, B.data(), N, c, &pre)) {
            cpu::opt_release();
            r.status = "unsupported";
            csv.write(r);
            continue;
          }
          r.preprocess_ms = pre;
        }

        // Correctness gate. C starts as NaN so a skipped output fails, except for aocl: AOCL-Sparse 6.0's fused
        // csrmm kernels compute beta * C even when beta = 0, so 0 * NaN would stay NaN (D-203); it gets a zero C.
        std::fill_n(C.get(), size_t(A.M) * N,
                    c.algo == Algo::Aocl ? 0.0f : std::numeric_limits<float>::quiet_NaN());
        double t0 = omp_get_wtime();
        cpu::run_config(c, A, B.data(), C.get(), N, busy.data());
        const double first = omp_get_wtime() - t0;
        if (c.algo == Algo::Mkl) cpu::mkl_fetch(C.get(), A.M, N);  // +col: row-major copy for validation only
        r.t_first_ms = first * 1e3;
        Validation v;
        if (c.bf16) {
          if (!cache_bf) {
            B_bf = cpu::bf16_rounded(B.data(), B.size());
            cache_bf.reset(new ReferenceCache(A, B_bf.data(), N, cr));
          }
          v = cache_bf->ok() ? cache_bf->validate(C.get(), kBf16RelExtra)
                             : validate_spmm(A, B_bf.data(), C.get(), N, cr, kBf16RelExtra);
        } else {
          v = cache.ok() ? cache.validate(C.get()) : validate_spmm(A, B.data(), C.get(), N, cr);
        }
        r.correct = v.ok ? 1 : 0;
        r.max_err = v.max_rel_err;
        if (!v.ok) {
          r.status = "wrong";
          ++wrong;
          csv.write(r);
          cpu::opt_release();
          std::fprintf(stderr, "N=%-4d T=%-2d %-24s WRONG: %s\n", N, threads, c.label().c_str(), v.first_bad.c_str());
          continue;
        }

        const int warm = first > 1.0 ? std::min(o.warmup, 1) : o.warmup;
        for (int w = 0; w < warm; ++w) cpu::run_config(c, A, B.data(), C.get(), N, busy.data());
        // A timed rep is `iters` back-to-back calls lasting >= kMinRepS: a single 10 us call (Cora at
        // 16 threads) is at the mercy of OS jitter (the rehearsal saw CVs up to 76%).
        const int iters = first >= kMinRepS ? 1 : std::clamp(int(std::ceil(kMinRepS / std::max(first, 1e-7))), 1, 10000);
        const int reps =
            std::clamp(int(std::ceil(o.target_s / std::max(first * iters, 1e-6))), 3, std::max(3, o.reps));
        std::vector<double> times, imbal;
        for (int k = 0; k < reps; ++k) {
          std::fill(busy.begin(), busy.end(), 0.0);
          t0 = omp_get_wtime();
          for (int it = 0; it < iters; ++it) cpu::run_config(c, A, B.data(), C.get(), N, busy.data());
          times.push_back((omp_get_wtime() - t0) * 1e3 / iters);  // busy[] holds the last call's times
          if (c.algo == Algo::OmpRows || c.algo == Algo::Blocked) {
            double mx = 0, sum = 0;
            for (int t = 0; t < threads; ++t) {
              mx = std::max(mx, busy[size_t(t)]);
              sum += busy[size_t(t)];
            }
            if (sum > 0) imbal.push_back(mx / (sum / threads));
          }
        }
        if (c.algo == Algo::Mkl) cpu::mkl_release();
        if (c.algo == Algo::Aocl) cpu::aocl_release();
        cpu::opt_release();
        const Stats st = stats_of(times);
        apply_stats(r, st);
        r.trials = reps;
        r.iters = iters;
        r.gflops = gflops(A.nnz, N, st.median);
        r.gbps_ideal = ideal_bytes(feat, N) / (st.median * 1e6);
        if (!imbal.empty()) r.imbalance = stats_of(imbal).median;
        csv.write(r);
        std::fprintf(stderr, "N=%-4d T=%-2d %-24s %10.3f ms %7.1f GFLOPS cv %4.1f%%%s\n", N, threads,
                     c.label().c_str(), st.median, r.gflops, 100 * st.cv,
                     imbal.empty() ? "" : (" imb " + std::to_string(r.imbalance).substr(0, 4)).c_str());
        if (c.algo == Algo::Serial) serial_done = true;
      }
    }
  }
  mark_done(o.out, csv.rows(), wrong);
  std::fprintf(stderr, "== done: %d rows, %d wrong\n", csv.rows(), wrong);
  return 0;
}
