// GPU benchmark driver: validate, then time, SpMM variants on one matrix.
//
//   bench_gpu --matrix f.csrbin --out results.csv [options]
//
// Options
//   --N 16,32,...          feature widths (default 128,256,512)
//   --variants LIST        comma-separated, see below (default legacy,paper,cusparse)
//   --autotune             add every valid crc config (CF x RPB x VEC, LDG on) + naive CF1-8
//   --swizzle-top K        re-run the K fastest crc configs of each N with row swizzle (default 3 with --autotune)
//   --ldg-ablation         re-run the fastest crc config of each N with the other LDG setting
//   --exp ID               experiment id recorded in every row (default adhoc)
//   --skip-existing        exit at once if <out>.done exists (resume after a failed array)
//   --profile              no timing: after validation, one launch per variant inside
//                          cudaProfilerStart/Stop and an NVTX range "variant@N" (for ncu
//                          --profile-from-start off --print-nvtx-rename kernel)
//   --device D --device-name SUBSTR --warmup 10 --trials 5 --target-ms 50
//
// Variants
//   legacy | legacyK                       the authors' kernels (K = 0..4), paper launch config
//   paper                                  ours at the paper's settings: naive_cf1_rpb8 and
//                                          crc_cf{1,2,4,8}_rpb8_v1_ldg0_sw0
//   naive_cfX_rpbY                         our Algorithm 1
//   crc_cfX_rpbY[_vV][_ldgL][_swS]         our Algorithms 2+3 (defaults v1, ldg1, sw0)
//   cusparse | cusparse_default | cusparse_csr_alg{1,2,3}
//   selector                               the learned selector's choice for this matrix and N
//                                          (include/selector_generated.hpp); row variant = "selector"
//
// Protocol per (variant, N): C poisoned with NaN, 1 launch (t_first_ms), validation against the
// double-precision reference (a failing variant gets correct=0, status=wrong and is not timed),
// `warmup` launches, then `trials` timed trials of clamp(target_ms / t_single, 3, 100)
// back-to-back launches (warm L2, like the paper). Output: CSV schema v2 (bench_common.hpp),
// device/toolkit metadata in <out>.meta.jsonl, and <out>.done when the matrix is finished.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <nvtx3/nvToolsExt.h>

#include "bench_common.hpp"
#include "csr.hpp"
#include "cusparse_spmm.cuh"
#include "features.hpp"
#include "gespmm.cuh"
#include "legacy_kernels.cuh"
#include "reference.hpp"
#include "rng.hpp"
#include "selector_generated.hpp"

using namespace gespmm;

#define CUDA_OK(x)                                                                                  \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(3);                                                                                 \
    }                                                                                               \
  } while (0)

namespace {

struct Options {
  std::string matrix, out, variants = "legacy,paper,cusparse", device_name, exp = "adhoc";
  std::vector<int> Ns = {128, 256, 512};
  int device = 0, warmup = 10, trials = 5, swizzle_top = -1;
  double target_ms = 50;
  bool autotune = false, ldg_ablation = false, skip_existing = false, profile = false;
};

enum class Kind { Legacy, Ours, Cusparse, Selector };

struct Variant {
  Kind kind;
  int legacy_method = 0;  // Legacy
  KernelConfig cfg;       // Ours
  int alg = 0;            // Cusparse: index into kCusparseAlgs
  std::string label;
};

Variant ours(const KernelConfig& c) { return {Kind::Ours, 0, c, 0, c.name()}; }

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

// crc_cf2_rpb8, crc_cf2_rpb8_v4, crc_cf2_rpb8_v4_ldg0_sw1, ...
bool parse_crc(const std::string& t, KernelConfig& c) {
  if (t.rfind("crc_cf", 0) != 0) return false;
  c = KernelConfig{};
  c.crc = true;
  int n = 0;
  if (std::sscanf(t.c_str(), "crc_cf%d_rpb%d%n", &c.cf, &c.rpb, &n) != 2) return false;
  std::string rest = t.substr(size_t(n));
  while (!rest.empty()) {
    int v = 0, m = 0;
    if (std::sscanf(rest.c_str(), "_v%d%n", &v, &m) == 1) c.vec = v;
    else if (std::sscanf(rest.c_str(), "_ldg%d%n", &v, &m) == 1) c.ldg = v != 0;
    else if (std::sscanf(rest.c_str(), "_sw%d%n", &v, &m) == 1) c.swizzle = v != 0;
    else return false;
    rest = rest.substr(size_t(m));
  }
  return true;
}

std::vector<Variant> parse_variants(const std::string& spec) {
  std::vector<Variant> out;
  for (const std::string& t : split(spec)) {
    KernelConfig c;
    int a = 0, b = 0;
    if (t == "legacy") {
      for (int m = 0; m < 5; ++m) out.push_back({Kind::Legacy, m, {}, 0, "legacy" + std::to_string(m)});
    } else if (t.size() == 7 && t.rfind("legacy", 0) == 0 && t[6] >= '0' && t[6] <= '4') {
      out.push_back({Kind::Legacy, t[6] - '0', {}, 0, t});
    } else if (t == "paper") {
      out.push_back(ours({false, 1, 8, 1, false, false}));
      for (int cf : {1, 2, 4, 8}) out.push_back(ours({true, cf, 8, 1, false, false}));
    } else if (std::sscanf(t.c_str(), "naive_cf%d_rpb%d", &a, &b) == 2) {
      out.push_back(ours({false, a, b, 1, false, false}));
    } else if (parse_crc(t, c)) {
      out.push_back(ours(c));
    } else if (t == "selector") {
      out.push_back({Kind::Selector, 0, {}, 0, "selector"});
    } else if (t == "cusparse") {
      for (int k = 0; k < 4; ++k) out.push_back({Kind::Cusparse, 0, {}, k, kCusparseAlgs[k].name});
    } else {
      bool found = false;
      for (int k = 0; k < 4; ++k)
        if (t == kCusparseAlgs[k].name) {
          out.push_back({Kind::Cusparse, 0, {}, k, t});
          found = true;
        }
      if (!found) throw std::runtime_error("unknown variant '" + t + "'");
    }
  }
  return out;
}

// Every crc config worth running at this N (LDG on, no swizzle) + naive CF 1-8 at RPB 8.
// A block column spans 32*CF*VEC outputs; configs wider than N only idle lanes, except the
// narrowest one, which must exist for small N.
std::vector<Variant> autotune_grid(int N) {
  std::vector<Variant> v;
  for (int cf : {1, 2, 4, 8}) {
    KernelConfig n{false, cf, 8, 1, false, false};
    if (32 * cf <= std::max(N, 32)) v.push_back(ours(n));
  }
  for (int cf : {1, 2, 4, 8})
    for (int vec : {1, 2, 4}) {
      if (N % vec != 0) continue;
      if (32 * cf * vec > N && !(cf == 1 && vec == 1)) continue;
      for (int rpb : {1, 2, 4, 8, 16}) v.push_back(ours({true, cf, rpb, vec, true, false}));
    }
  return v;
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
    else if (k == "--autotune") o.autotune = true;
    else if (k == "--swizzle-top") o.swizzle_top = std::atoi(val().c_str());
    else if (k == "--ldg-ablation") o.ldg_ablation = true;
    else if (k == "--exp") o.exp = val();
    else if (k == "--skip-existing") o.skip_existing = true;
    else if (k == "--profile") o.profile = true;
    else if (k == "--device") o.device = std::atoi(val().c_str());
    else if (k == "--device-name") o.device_name = val();
    else if (k == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (k == "--trials") o.trials = std::atoi(val().c_str());
    else if (k == "--target-ms") o.target_ms = std::atof(val().c_str());
    else throw std::runtime_error("unknown option " + k);
  }
  if (o.matrix.empty() || o.out.empty()) throw std::runtime_error("--matrix and --out are required");
  if (o.swizzle_top < 0) o.swizzle_top = o.autotune ? 3 : 0;
  return o;
}

struct Timing {
  Stats st;
  int iters = 0;
};

template <typename F>
Timing time_launches(F&& launch, const Options& o) {
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  for (int w = 0; w < o.warmup; ++w) launch();
  CUDA_OK(cudaEventRecord(e0));
  launch();
  CUDA_OK(cudaEventRecord(e1));
  CUDA_OK(cudaEventSynchronize(e1));
  float single = 0;
  CUDA_OK(cudaEventElapsedTime(&single, e0, e1));
  Timing t;
  t.iters = std::clamp(int(std::ceil(o.target_ms / std::max(single, 1e-3f))), 3, 100);
  std::vector<double> per_launch;
  for (int tr = 0; tr < o.trials; ++tr) {
    CUDA_OK(cudaEventRecord(e0));
    for (int i = 0; i < t.iters; ++i) launch();
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    CUDA_OK(cudaGetLastError());
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    per_launch.push_back(double(ms) / t.iters);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  t.st = stats_of(per_launch);
  return t;
}

void write_meta(const Options& o, const cudaDeviceProp& p, const std::string& matrix, const std::string& run_id,
                cusparseHandle_t h, bool truncate) {
  int driver = 0, runtime = 0, csp = 0, clock_khz = 0, mem_khz = 0, bus = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cusparseGetVersion(h, &csp);
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, o.device);
  cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, o.device);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, o.device);
  char uuid[40] = {0};
  for (int k = 0; k < 16; ++k) std::snprintf(uuid + 2 * k, 3, "%02x", (unsigned char)p.uuid.bytes[k]);
  FILE* f = std::fopen((o.out + ".meta.jsonl").c_str(), truncate ? "w" : "a");
  if (!f) return;
  std::fprintf(f,
               "{\"ts\":\"%s\",\"run_id\":\"%s\",\"exp_id\":\"%s\",\"git_commit\":\"%s\",\"host\":\"%s\","
               "\"slurm_job\":\"%s\",\"slurm_task\":\"%s\",\"matrix\":\"%s\",\"device\":\"%s\",\"uuid\":\"%s\","
               "\"cc\":\"%d.%d\",\"sms\":%d,\"l2_mib\":%.1f,\"mem_gib\":%.1f,\"max_sm_clock_mhz\":%d,"
               "\"mem_clock_mhz\":%d,\"bus_bits\":%d,\"driver\":%d,\"runtime\":%d,\"cusparse\":%d,"
               "\"warmup\":%d,\"trials\":%d,\"target_ms\":%g,\"variants\":\"%s\",\"autotune\":%d,"
               "\"selector_model\":\"%s\",\"selector_trained_on\":\"%s\"}\n",
               now_iso().c_str(), run_id.c_str(), o.exp.c_str(), git_commit(), hostname().c_str(),
               std::getenv("SLURM_ARRAY_JOB_ID") ? std::getenv("SLURM_ARRAY_JOB_ID") : "",
               std::getenv("SLURM_ARRAY_TASK_ID") ? std::getenv("SLURM_ARRAY_TASK_ID") : "", matrix.c_str(), p.name,
               uuid, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1048576.0,
               p.totalGlobalMem / 1073741824.0, clock_khz / 1000, mem_khz / 1000, bus, driver, runtime, csp, o.warmup,
               o.trials, o.target_ms, o.variants.c_str(), int(o.autotune), kSelectorModel, kSelectorTrainedOn);
  std::fclose(f);
}

// Copy the rows the validator will look at back to the host (all of them, or the sample).
// The host buffer is left uninitialised elsewhere so large sampled problems don't touch M*N floats.
void fetch_checked_rows(const float* dC, float* hC, int M, int N, const CheckRows& cr) {
  if (cr.full) {
    CUDA_OK(cudaMemcpy(hC, dC, size_t(M) * N * sizeof(float), cudaMemcpyDeviceToHost));
    return;
  }
  for (int i : cr.rows)
    CUDA_OK(cudaMemcpy(hC + size_t(i) * N, dC + size_t(i) * N, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
}

// Everything that stays fixed while one matrix is benchmarked.
struct Bench {
  Options o;
  cudaDeviceProp prop{};
  Csr A;
  Features feat;
  std::string name;
  cusparseHandle_t handle = nullptr;
  int *d_rowptr = nullptr, *d_colind = nullptr;
  float* d_val = nullptr;
  RowPerm perm;
  float perm_ms = 0;
  CsvWriter* csv = nullptr;
  int wrong = 0;

  ResultRow base_row(const Variant& v, int N) const {
    ResultRow r;
    r.backend = "gpu";
    r.N = N;
    r.variant = v.label;
    r.kernel = v.label;
    r.timing_mode = "warm";
    if (v.kind == Kind::Legacy) {
      r.kernel = legacy::kMethodCRC[v.legacy_method] ? "legacy_crc" : "legacy_naive";
      r.cf = legacy::kMethodCF[v.legacy_method];
      r.rpb = legacy::kPaperTileRow;
      r.vec = 1; r.ldg = 0; r.swizzle = 0;
    } else if (v.kind == Kind::Ours) {
      r.kernel = v.cfg.crc ? "crc" : "naive";
      r.cf = v.cfg.cf; r.rpb = v.cfg.rpb; r.vec = v.cfg.vec;
      r.ldg = v.cfg.ldg; r.swizzle = v.cfg.swizzle;
    }
    return r;
  }

  // Validate + time one variant at one N; writes its row and returns it.
  ResultRow run(const Variant& v, int N, float* d_B, float* d_C, const std::vector<float>& B, const CheckRows& cr,
                float* hC) {
    ResultRow r = base_row(v, N);
    std::function<void()> launch;
    std::unique_ptr<CusparseSpmm> csp;

    if (v.kind == Kind::Legacy) {
      if (!legacy::legacy_fits(A.M, A.K, N)) {
        r.status = "skipped_overflow";
        csv->write(r);
        std::fprintf(stderr, "N=%-4d %-28s skipped (32-bit offsets overflow)\n", N, v.label.c_str());
        return r;
      }
      const int m = v.legacy_method;
      launch = [=] { legacy::spmmWrapper(m, legacy::kPaperTileRow, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C); };
      r.grid_x = (A.M + legacy::kPaperTileRow - 1) / legacy::kPaperTileRow;
      r.grid_y = (N + 32 * r.cf - 1) / (32 * r.cf);
      r.block_x = (m == 0 && N <= 32) ? N : 32;
      r.block_y = legacy::kPaperTileRow;
    } else if (v.kind == Kind::Ours) {
      const KernelConfig cfg = v.cfg;
      if (!config_valid(cfg, N)) {
        r.status = "unsupported";
        csv->write(r);
        return r;
      }
      const int* p = cfg.swizzle ? perm.perm() : nullptr;
      if (cfg.swizzle) r.preprocess_ms = perm_ms;
      launch = [=] { launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, p); };
      const dim3 g = grid_of(cfg, A.M, N), b = block_of(cfg);
      r.grid_x = int(g.x); r.grid_y = int(g.y); r.block_x = int(b.x); r.block_y = int(b.y);
    } else {
      csp.reset(new CusparseSpmm(handle));
      float pre_ms = 0;
      cusparseStatus_t s = csp->setup(kCusparseAlgs[v.alg].alg, A.M, A.K, N, int(A.nnz), d_rowptr, d_colind, d_val,
                                      d_B, d_C, &pre_ms);
      if (s != CUSPARSE_STATUS_SUCCESS) {
        r.status = s == CUSPARSE_STATUS_ALLOC_FAILED ? "oom" : "unsupported";
        csv->write(r);
        std::fprintf(stderr, "N=%-4d %-28s %s (%s)\n", N, v.label.c_str(), r.status.c_str(), cusparseGetErrorString(s));
        return r;
      }
      r.preprocess_ms = pre_ms;
      CusparseSpmm* raw = csp.get();
      launch = [raw] { raw->run(); };
    }

    // Correctness gate: poison C, one launch (timed as t_first), compare with the reference.
    CUDA_OK(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));  // 0xFFFFFFFF = NaN
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventRecord(e0));
    launch();
    CUDA_OK(cudaEventRecord(e1));
    cudaError_t err = cudaEventSynchronize(e1);
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
      r.status = "failed";
      r.correct = 0;
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s launch failed: %s (aborting, device state is lost)\n", N, v.label.c_str(),
                   cudaGetErrorString(err));
      std::exit(3);
    }
    float first = 0;
    cudaEventElapsedTime(&first, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    r.t_first_ms = first;

    fetch_checked_rows(d_C, hC, A.M, N, cr);
    const Validation val = validate_spmm(A, B.data(), hC, N, cr);
    r.correct = val.ok ? 1 : 0;
    r.max_err = val.max_rel_err;
    if (!val.ok) {
      r.status = "wrong";
      ++wrong;
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s WRONG: %lld/%lld bad, first: %s\n", N, v.label.c_str(),
                   (long long)val.n_bad, (long long)val.n_checked, val.first_bad.c_str());
      return r;
    }

    if (o.profile) {  // one launch for the profiler, named after the variant
      const std::string range = v.label + "@" + std::to_string(N);
      nvtxRangePushA(range.c_str());
      CUDA_OK(cudaProfilerStart());
      launch();
      CUDA_OK(cudaDeviceSynchronize());
      CUDA_OK(cudaProfilerStop());
      nvtxRangePop();
      r.timing_mode = "profile";
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s profiled\n", N, v.label.c_str());
      return r;
    }

    const Timing t = time_launches(launch, o);
    apply_stats(r, t.st);
    r.trials = o.trials;
    r.iters = t.iters;
    r.gflops = gflops(A.nnz, N, t.st.median);
    r.gbps_ideal = ideal_bytes(feat, N) / (t.st.median * 1e6);
    csv->write(r);
    std::fprintf(stderr, "N=%-4d %-28s %9.4f ms %8.1f GFLOPS cv %4.1f%%\n", N, v.label.c_str(), t.st.median,
                 r.gflops, 100 * t.st.cv);
    return r;
  }
};

}  // namespace

int main(int argc, char** argv) {
  Bench b;
  std::vector<Variant> base;
  try {
    b.o = parse_args(argc, argv);
    base = parse_variants(b.o.variants);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }
  Options& o = b.o;
  if (o.skip_existing && is_done(o.out)) {
    std::fprintf(stderr, "bench_gpu: %s already done, skipping\n", o.out.c_str());
    return 0;
  }

  CUDA_OK(cudaSetDevice(o.device));
  CUDA_OK(cudaGetDeviceProperties(&b.prop, o.device));
  if (!o.device_name.empty() && std::string(b.prop.name).find(o.device_name) == std::string::npos) {
    std::fprintf(stderr, "bench_gpu: device %d is '%s', expected '%s'\n", o.device, b.prop.name,
                 o.device_name.c_str());
    return 2;
  }
  try {
    b.A = load_csrbin(o.matrix);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }
  const Csr& A = b.A;
  b.name = matrix_name(o.matrix);
  b.feat = compute_features(A);
  std::fprintf(stderr, "== %s on %s: M=%d K=%d nnz=%lld mean_deg=%.2f cov=%.2f (commit %s)\n", b.name.c_str(),
               b.prop.name, A.M, A.K, (long long)A.nnz, b.feat.mean_deg, b.feat.cov, git_commit());

  if (cusparseCreate(&b.handle) != CUSPARSE_STATUS_SUCCESS) {
    std::fprintf(stderr, "bench_gpu: cusparseCreate failed\n");
    return 3;
  }
  const std::string run_id = make_run_id();
  std::remove(done_path(o.out).c_str());  // this output is being (re)built
  write_meta(o, b.prop, b.name, run_id, b.handle, /*truncate=*/true);
  CsvWriter csv(o.out, b.prop.name, b.name, b.feat, run_id, o.exp, /*truncate=*/true);
  b.csv = &csv;

  CUDA_OK(cudaMalloc(&b.d_rowptr, (size_t(A.M) + 1) * sizeof(int)));
  CUDA_OK(cudaMalloc(&b.d_colind, std::max<size_t>(1, size_t(A.nnz)) * sizeof(int)));
  CUDA_OK(cudaMalloc(&b.d_val, std::max<size_t>(1, size_t(A.nnz)) * sizeof(float)));
  CUDA_OK(cudaMemcpy(b.d_rowptr, A.rowptr.data(), (size_t(A.M) + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.d_colind, A.colind.data(), size_t(A.nnz) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.d_val, A.val.data(), size_t(A.nnz) * sizeof(float), cudaMemcpyHostToDevice));
  b.perm_ms = b.perm.build(b.d_rowptr, A.M, b.feat.max_deg);  // swizzle preprocessing, once per matrix
  CUDA_OK(cudaGetLastError());

  for (int N : o.Ns) {
    // Variant list for this N, de-duplicated by label, in a stable order.
    std::vector<Variant> vs;
    std::set<std::string> seen;
    auto add = [&](const Variant& v) {
      if (seen.insert(v.label).second) vs.push_back(v);
    };
    for (const auto& v : base) {
      if (v.kind != Kind::Selector) {
        add(v);
        continue;
      }
      const SelectedConfig sc = select_config(b.feat, N);  // resolved per N from cheap features
      Variant sv{Kind::Ours, 0, KernelConfig{true, sc.cf, sc.rpb, sc.vec, true, false}, 0, "selector"};
      add(sv);
    }
    if (o.autotune)
      for (const auto& v : autotune_grid(N)) add(v);

    float *d_B = nullptr, *d_C = nullptr;
    if (cudaMalloc(&d_B, size_t(A.K) * N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_C, size_t(A.M) * N * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      if (d_B) cudaFree(d_B);
      std::fprintf(stderr, "N=%d: out of device memory, skipping\n", N);
      for (const auto& v : vs) {
        ResultRow r = b.base_row(v, N);
        r.status = "oom";
        csv.write(r);
      }
      continue;
    }
    const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
    CUDA_OK(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
    const CheckRows cr = select_check_rows(A, N);
    std::unique_ptr<float[]> hC(new float[size_t(A.M) * N]);

    std::vector<std::pair<double, KernelConfig>> crc_times;  // for the follow-up passes
    for (const auto& v : vs) {
      ResultRow r = b.run(v, N, d_B, d_C, B, cr, hC.get());
      if (!o.profile && v.kind == Kind::Ours && v.cfg.crc && !v.cfg.swizzle && r.correct == 1 && r.status == "ok")
        crc_times.push_back({r.time_ms_med, v.cfg});
    }
    std::sort(crc_times.begin(), crc_times.end(), [](const auto& a, const auto& b2) { return a.first < b2.first; });

    // Follow-up 1: the fastest configs again with row swizzle.
    for (int k = 0; k < o.swizzle_top && k < int(crc_times.size()); ++k) {
      KernelConfig c = crc_times[size_t(k)].second;
      c.swizzle = true;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    // Follow-up 2: the fastest config with the other LDG setting.
    if (o.ldg_ablation && !crc_times.empty()) {
      KernelConfig c = crc_times.front().second;
      c.ldg = !c.ldg;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    cudaFree(d_B);
    cudaFree(d_C);
  }

  cudaFree(b.d_rowptr);
  cudaFree(b.d_colind);
  cudaFree(b.d_val);
  cusparseDestroy(b.handle);
  mark_done(o.out, csv.rows(), b.wrong);
  std::fprintf(stderr, "== done: %d rows, %d wrong\n", csv.rows(), b.wrong);
  return 0;
}
