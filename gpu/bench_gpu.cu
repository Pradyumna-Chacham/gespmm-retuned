// GPU benchmark driver: validate, then time, every requested SpMM variant on one matrix.
//
//   bench_gpu --matrix f.csrbin --out results.csv [--N 128,256,512] [--variants legacy,paper,cusparse]
//             [--device 0] [--device-name "5060"] [--warmup 10] [--trials 5] [--target-ms 50]
//
// Variants (comma-separated):
//   legacy            the authors' five kernels (legacy0..legacy4), paper launch config
//   legacyK           one of them (K = 0..4)
//   paper             our kernels at the paper's settings: naive_cf1_rpb8, crc_cf{1,2,4,8}_rpb8
//   naive_cfX_rpbY    our Algorithm 1 (X = 1,2,4,8; Y = 1,2,4,8,16)
//   crc_cfX_rpbY      our Algorithms 2+3
//   cusparse          all four cusparseSpMM algorithms; or cusparse_default, cusparse_csr_alg{1,2,3}
//
// Protocol per (variant, N): output poisoned with NaN, 1 launch, validated against the
// double-precision reference (a failing variant is recorded with correct=0 and never timed),
// then `warmup` launches and `trials` timed trials of clamp(target_ms / t_single, 3, 100)
// back-to-back launches each (warm L2, like the paper). Median and min per-launch time go to
// the CSV. Device and toolkit metadata go to <out>.meta.jsonl.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

#include "bench_common.hpp"
#include "csr.hpp"
#include "cusparse_spmm.cuh"
#include "features.hpp"
#include "gespmm.cuh"
#include "legacy_kernels.cuh"
#include "reference.hpp"
#include "rng.hpp"

using namespace gespmm;

#define CUDA_OK(x)                                                                               \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(3);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

struct Options {
  std::string matrix, out, variants = "legacy,paper,cusparse", device_name;
  std::vector<int> Ns = {128, 256, 512};
  int device = 0, warmup = 10, trials = 5;
  double target_ms = 50;
};

enum class Kind { Legacy, Ours, Cusparse };

struct Variant {
  Kind kind;
  int legacy_method = 0;  // Legacy
  KernelConfig cfg;       // Ours
  int alg = 0;            // Cusparse: index into kCusparseAlgs
  std::string label;
};

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    v.push_back(std::atoi(s.substr(p, q - p).c_str()));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return v;
}

std::vector<Variant> parse_variants(const std::string& spec) {
  std::vector<Variant> out;
  size_t p = 0;
  while (p <= spec.size()) {
    size_t q = spec.find(',', p);
    std::string t = spec.substr(p, q == std::string::npos ? std::string::npos : q - p);
    int a = 0, b = 0;
    if (t == "legacy") {
      for (int m = 0; m < 5; ++m) out.push_back({Kind::Legacy, m, {}, 0, "legacy" + std::to_string(m)});
    } else if (t.size() == 7 && t.rfind("legacy", 0) == 0 && t[6] >= '0' && t[6] <= '4') {
      out.push_back({Kind::Legacy, t[6] - '0', {}, 0, t});
    } else if (t == "paper") {
      for (auto c : {KernelConfig{false, 1, 8}, KernelConfig{true, 1, 8}, KernelConfig{true, 2, 8},
                     KernelConfig{true, 4, 8}, KernelConfig{true, 8, 8}})
        out.push_back({Kind::Ours, 0, c, 0, c.name()});
    } else if (std::sscanf(t.c_str(), "naive_cf%d_rpb%d", &a, &b) == 2) {
      KernelConfig c{false, a, b};
      out.push_back({Kind::Ours, 0, c, 0, c.name()});
    } else if (std::sscanf(t.c_str(), "crc_cf%d_rpb%d", &a, &b) == 2) {
      KernelConfig c{true, a, b};
      out.push_back({Kind::Ours, 0, c, 0, c.name()});
    } else if (t == "cusparse") {
      for (int k = 0; k < 4; ++k) out.push_back({Kind::Cusparse, 0, {}, k, kCusparseAlgs[k].name});
    } else {
      bool found = false;
      for (int k = 0; k < 4; ++k)
        if (t == kCusparseAlgs[k].name) { out.push_back({Kind::Cusparse, 0, {}, k, t}); found = true; }
      if (!found) throw std::runtime_error("unknown variant '" + t + "'");
    }
    if (q == std::string::npos) break;
    p = q + 1;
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
    else if (k == "--N") o.Ns = parse_ints(val());
    else if (k == "--variants") o.variants = val();
    else if (k == "--device") o.device = std::atoi(val().c_str());
    else if (k == "--device-name") o.device_name = val();
    else if (k == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (k == "--trials") o.trials = std::atoi(val().c_str());
    else if (k == "--target-ms") o.target_ms = std::atof(val().c_str());
    else throw std::runtime_error("unknown option " + k);
  }
  if (o.matrix.empty() || o.out.empty()) throw std::runtime_error("--matrix and --out are required");
  return o;
}

template <typename F>
Stats time_launches(F&& launch, const Options& o) {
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
  const int iters = std::clamp(int(std::ceil(o.target_ms / std::max(single, 1e-3f))), 3, 100);
  std::vector<double> per_launch;
  for (int t = 0; t < o.trials; ++t) {
    CUDA_OK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    CUDA_OK(cudaGetLastError());
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    per_launch.push_back(double(ms) / iters);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return stats_of(per_launch);
}

void write_meta(const Options& o, const cudaDeviceProp& p, const std::string& matrix, cusparseHandle_t h) {
  int driver = 0, runtime = 0, csp = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cusparseGetVersion(h, &csp);
  int clock_khz = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, o.device);
  FILE* f = std::fopen((o.out + ".meta.jsonl").c_str(), "a");
  if (!f) return;
  std::fprintf(f,
               "{\"ts\":\"%s\",\"host\":\"%s\",\"matrix\":\"%s\",\"device\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,"
               "\"l2_mib\":%.1f,\"mem_gib\":%.1f,\"max_sm_clock_mhz\":%d,\"driver\":%d,\"runtime\":%d,\"cusparse\":%d}\n",
               now_iso().c_str(), hostname().c_str(), matrix.c_str(), p.name, p.major, p.minor, p.multiProcessorCount,
               p.l2CacheSize / 1048576.0, p.totalGlobalMem / 1073741824.0, clock_khz / 1000, driver, runtime, csp);
  std::fclose(f);
}

// Copy the rows the validator will look at (all of them, or a sample) back to the host.
// The host buffer is left uninitialised elsewhere so large sampled problems don't touch M*N floats.
void fetch_checked_rows(const float* dC, float* hC, int M, int N, const CheckRows& cr) {
  if (cr.full) {
    CUDA_OK(cudaMemcpy(hC, dC, size_t(M) * N * sizeof(float), cudaMemcpyDeviceToHost));
    return;
  }
  for (int i : cr.rows)
    CUDA_OK(cudaMemcpy(hC + size_t(i) * N, dC + size_t(i) * N, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  std::vector<Variant> variants;
  try {
    o = parse_args(argc, argv);
    variants = parse_variants(o.variants);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }

  CUDA_OK(cudaSetDevice(o.device));
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, o.device));
  if (!o.device_name.empty() && std::string(prop.name).find(o.device_name) == std::string::npos) {
    std::fprintf(stderr, "bench_gpu: device %d is '%s', expected '%s'\n", o.device, prop.name, o.device_name.c_str());
    return 2;
  }

  Csr A;
  try {
    A = load_csrbin(o.matrix);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }
  const std::string name = matrix_name(o.matrix);
  const Features feat = compute_features(A);
  std::fprintf(stderr, "== %s on %s: M=%d K=%d nnz=%lld mean_deg=%.2f cov=%.2f\n", name.c_str(), prop.name, A.M, A.K,
               (long long)A.nnz, feat.mean_deg, feat.cov);

  cusparseHandle_t handle;
  if (cusparseCreate(&handle) != CUSPARSE_STATUS_SUCCESS) {
    std::fprintf(stderr, "bench_gpu: cusparseCreate failed\n");
    return 3;
  }
  write_meta(o, prop, name, handle);
  CsvWriter csv(o.out, prop.name, name, feat);

  int *d_rowptr = nullptr, *d_colind = nullptr;
  float* d_val = nullptr;
  CUDA_OK(cudaMalloc(&d_rowptr, (size_t(A.M) + 1) * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_colind, std::max<size_t>(1, size_t(A.nnz)) * sizeof(int)));
  CUDA_OK(cudaMalloc(&d_val, std::max<size_t>(1, size_t(A.nnz)) * sizeof(float)));
  CUDA_OK(cudaMemcpy(d_rowptr, A.rowptr.data(), (size_t(A.M) + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_colind, A.colind.data(), size_t(A.nnz) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_val, A.val.data(), size_t(A.nnz) * sizeof(float), cudaMemcpyHostToDevice));

  for (int N : o.Ns) {
    auto base_row = [&](const Variant& v) {
      ResultRow r;
      r.backend = "gpu";
      r.N = N;
      r.kernel = v.label;
      if (v.kind == Kind::Legacy) {
        r.kernel = legacy::kMethodCRC[v.legacy_method] ? "legacy_crc" : "legacy_naive";
        r.cf = legacy::kMethodCF[v.legacy_method];
        r.rpb = legacy::kPaperTileRow;
        r.vec = 1; r.ldg = 0; r.swizzle = 0;
      } else if (v.kind == Kind::Ours) {
        r.kernel = v.cfg.crc ? "crc" : "naive";
        r.cf = v.cfg.cf; r.rpb = v.cfg.rpb;
        r.vec = 1; r.ldg = 0; r.swizzle = 0;
      }
      return r;
    };

    // Dense operands for this N. On OOM, record every variant as oom and move on.
    float *d_B = nullptr, *d_C = nullptr;
    if (cudaMalloc(&d_B, size_t(A.K) * N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_C, size_t(A.M) * N * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      if (d_B) cudaFree(d_B);
      std::fprintf(stderr, "N=%d: out of device memory, skipping\n", N);
      for (const auto& v : variants) {
        ResultRow r = base_row(v);
        r.status = "oom";
        csv.write(r);
      }
      continue;
    }
    const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
    CUDA_OK(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
    const CheckRows cr = select_check_rows(A, N);
    std::unique_ptr<float[]> hC(new float[size_t(A.M) * N]);

    for (const auto& v : variants) {
      ResultRow r = base_row(v);
      std::function<void()> launch;
      std::unique_ptr<CusparseSpmm> csp;

      if (v.kind == Kind::Legacy) {
        if (!legacy::legacy_fits(A.M, A.K, N)) {
          r.status = "skipped_overflow";
          csv.write(r);
          std::fprintf(stderr, "N=%-4d %-18s skipped (32-bit offsets overflow)\n", N, v.label.c_str());
          continue;
        }
        const int m = v.legacy_method;
        launch = [&, m] {
          legacy::spmmWrapper(m, legacy::kPaperTileRow, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C);
        };
      } else if (v.kind == Kind::Ours) {
        const KernelConfig cfg = v.cfg;
        launch = [&, cfg] { launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C); };
      } else {
        csp.reset(new CusparseSpmm(handle));
        float pre_ms = 0;
        cusparseStatus_t s = csp->setup(kCusparseAlgs[v.alg].alg, A.M, A.K, N, int(A.nnz), d_rowptr, d_colind,
                                        d_val, d_B, d_C, &pre_ms);
        if (s != CUSPARSE_STATUS_SUCCESS) {
          r.status = s == CUSPARSE_STATUS_ALLOC_FAILED ? "oom" : "unsupported";
          csv.write(r);
          std::fprintf(stderr, "N=%-4d %-18s %s (%s)\n", N, v.label.c_str(), r.status.c_str(), cusparseGetErrorString(s));
          continue;
        }
        r.preprocess_ms = pre_ms;
        CusparseSpmm* raw = csp.get();
        launch = [raw] { raw->run(); };
      }

      // Correctness gate: poison C, one launch, compare with the reference.
      CUDA_OK(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));  // 0xFFFFFFFF = NaN
      launch();
      cudaError_t err = cudaDeviceSynchronize();
      if (err == cudaSuccess) err = cudaGetLastError();
      if (err != cudaSuccess) {
        r.status = "failed";
        r.correct = 0;
        csv.write(r);
        std::fprintf(stderr, "N=%-4d %-18s launch failed: %s (aborting, device state is lost)\n", N,
                     v.label.c_str(), cudaGetErrorString(err));
        return 3;
      }
      fetch_checked_rows(d_C, hC.get(), A.M, N, cr);
      const Validation val = validate_spmm(A, B.data(), hC.get(), N, cr);
      r.correct = val.ok ? 1 : 0;
      r.max_err = val.max_rel_err;
      if (!val.ok) {
        csv.write(r);
        std::fprintf(stderr, "N=%-4d %-18s WRONG: %lld/%lld bad, first: %s\n", N, v.label.c_str(),
                     (long long)val.n_bad, (long long)val.n_checked, val.first_bad.c_str());
        continue;
      }

      const Stats st = time_launches(launch, o);
      r.time_ms_med = st.median;
      r.time_ms_min = st.min;
      r.gflops = gflops(A.nnz, N, st.median);
      csv.write(r);
      std::fprintf(stderr, "N=%-4d %-18s %9.4f ms  %8.1f GFLOPS  ok (max rel err %.1e)\n", N, v.label.c_str(),
                   st.median, r.gflops, val.max_rel_err);
    }
    cudaFree(d_B);
    cudaFree(d_C);
  }

  cudaFree(d_rowptr);
  cudaFree(d_colind);
  cudaFree(d_val);
  cusparseDestroy(handle);
  return 0;
}
