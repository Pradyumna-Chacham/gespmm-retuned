// XE (D-221 test E): time the cuSPARSE 11 SpMM paths the GE-SpMM paper compared against, on the same matrices as bench_gpu.
//
//   g++ -O2 -std=c++17 -fopenmp -Wno-deprecated-declarations -I<cusparse wheel>/include -I<cudart wheel>/include \
//       tools/csrmm2_bench.cpp -o csrmm2_bench -L<libdirs> -l:libcusparse.so.11 -l:libcudart.so.11.0 -Wl,-rpath,<libdirs>
//   csrmm2_bench --matrix f.csrbin --N 16,32,64,128,256,512 --out csrmm2_f.csv [--device-name SUBSTR]
//                [--warmup 10] [--trials 5] [--target-ms 50]
//
// Host C++ only (no nvcc): it needs just the CUDA 11.x cuSPARSE and runtime headers and shared libraries. In the XE job
// they come from the pip wheels nvidia-cusparse-cu11==11.7.5.86 and nvidia-cuda-runtime-cu11==11.8.89 unpacked in /tmp.
//
// Methods per (matrix, N), all fp32, alpha = 1, beta = 0:
//   csrmm2_nn           cusparseScsrmm2, opA = N, opB = N, B column-major (ldb = K), C column-major (ldc = M)
//   csrmm2_nt           cusparseScsrmm2, opA = N, opB = T, B row-major K x N (ldb = N, the faster legacy layout), C column-major
//   spmm11_default     cusparseSpMM (generic API of the same cuSPARSE 11), row-major B and C, CUSPARSE_SPMM_ALG_DEFAULT
//   spmm11_csr_alg1    ... CUSPARSE_SPMM_CSR_ALG1
//   spmm11_csr_alg2    ... CUSPARSE_SPMM_CSR_ALG2
//   spmm11_csr_alg3    ... CUSPARSE_SPMM_CSR_ALG3 (+ cusparseSpMM_preprocess, untimed), only when the header has it
//
// ASSUMPTION (CSR_ALG3 guard): CUSPARSE_SPMM_CSR_ALG3 and cusparseSpMM_preprocess were added together in cuSPARSE 11.7 (CUDA
// 11.7). Enum values cannot be tested with #ifdef, so the guard is on the version macros of cusparse.h (CUSPARSE_VER_MAJOR /
// CUSPARSE_VER_MINOR, defined by every CUDA 11 cusparse.h). If a header claims 11.7+ but lacks the enum, compile with
// -DXE_NO_ALG3 (the job script retries automatically). A method the library refuses at run time (NOT_SUPPORTED etc.,
// e.g. an algorithm that does not take this layout) is recorded with status "unsupported" and no time.
//
// Timing is bench_gpu's warm protocol (gpu/bench_gpu.cu time_launches): 10 warm-up launches, one event-timed launch to size
// the batch, iters = clamp(ceil(target_ms / t_single), 3, 100), 5 trials of `iters` back-to-back launches, the per-launch
// time of each trial is trial_ms / iters; time_ms_med = median over trials, time_cv = std / mean (sample std) over trials.
// Correctness: C is poisoned with NaN, one launch, then compared with the fp64 host reference using bench_gpu's own check
// (include/reference.hpp validate_spmm: |c - ref| <= 1e-5 * max(1, sqrt(len)) * sum|a*b| + 1e-6, same sampled rows).
// B is make_dense(K, N) with the repo's default seed, so every backend sees the same B. A failing method is not timed.
//
// Output CSV: matrix,N,method,time_ms_med,time_cv,status,cusparse_version,device   (status: ok | wrong | unsupported | skipped_oom)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

#include "../include/csr.hpp"
#include "../include/reference.hpp"
#include "../include/rng.hpp"

#if !defined(XE_NO_ALG3) && (CUSPARSE_VER_MAJOR > 11 || (CUSPARSE_VER_MAJOR == 11 && CUSPARSE_VER_MINOR >= 7))
#define XE_HAVE_ALG3 1
#else
#define XE_HAVE_ALG3 0
#endif

#define CK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) {                                                                               \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);        \
      std::exit(1);                                                                                        \
    }                                                                                                      \
  } while (0)
#define CKS(x)                                                                                             \
  do {                                                                                                     \
    cusparseStatus_t s_ = (x);                                                                             \
    if (s_ != CUSPARSE_STATUS_SUCCESS) {                                                                   \
      std::fprintf(stderr, "cuSPARSE error %d at %s:%d\n", int(s_), __FILE__, __LINE__);                   \
      std::exit(1);                                                                                        \
    }                                                                                                      \
  } while (0)

namespace {

using gespmm::Csr;

struct Options {
  std::string matrix, out, device_name;
  std::vector<int> Ns{16, 32, 64, 128, 256, 512};
  int warmup = 10, trials = 5;
  double target_ms = 50;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", k.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (k == "--matrix") o.matrix = val();
    else if (k == "--out") o.out = val();
    else if (k == "--device-name") o.device_name = val();
    else if (k == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (k == "--trials") o.trials = std::atoi(val().c_str());
    else if (k == "--target-ms") o.target_ms = std::atof(val().c_str());
    else if (k == "--N") {
      o.Ns.clear();
      std::string s = val();
      size_t p = 0;
      while (p <= s.size()) {
        size_t q = s.find(',', p);
        std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!t.empty()) o.Ns.push_back(std::atoi(t.c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      std::exit(2);
    }
  }
  if (o.matrix.empty() || o.out.empty() || o.Ns.empty() || o.warmup < 0 || o.trials < 1) {
    std::fprintf(stderr, "usage: csrmm2_bench --matrix f.csrbin --out f.csv [--N 16,32,...] [--device-name S]\n");
    std::exit(2);
  }
  return o;
}

struct Stat {
  double med = NAN, cv = NAN;
};

Stat stat_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  Stat s;
  s.med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  double mean = 0;
  for (double x : v) mean += x;
  mean /= double(n);
  double ss = 0;
  for (double x : v) ss += (x - mean) * (x - mean);
  const double sd = n > 1 ? std::sqrt(ss / double(n - 1)) : 0.0;
  s.cv = mean > 0 ? sd / mean : NAN;
  return s;
}

// bench_gpu's time_launches: warm-up, one timed launch to size the batch, `trials` batches.
Stat time_launches(const std::function<void()>& launch, const Options& o) {
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  for (int w = 0; w < o.warmup; ++w) launch();
  CK(cudaEventRecord(e0));
  launch();
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float single = 0;
  CK(cudaEventElapsedTime(&single, e0, e1));
  const int iters = int(std::clamp(std::ceil(o.target_ms / std::max(double(single), 1e-3)), 3.0, 100.0));
  std::vector<double> per;
  for (int t = 0; t < o.trials; ++t) {
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    per.push_back(double(ms) / iters);
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  return stat_of(per);
}

std::string version_string(int v) {  // 11705 -> "11.7.5"
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 100) + "." + std::to_string(v % 100);
}

// Device buffers shared by the methods of one (matrix, N).
struct Dev {
  int *rowptr = nullptr, *colind = nullptr;
  float* val = nullptr;
  float *Brm = nullptr, *Bcm = nullptr, *C = nullptr;
};

struct Ctx {
  const Options& o;
  const Csr& A;
  const std::string matrix_name, ver, dev_name;
  FILE* csv;
  cusparseHandle_t h;
  cusparseMatDescr_t descr;
  Dev d;
  std::vector<float> B;  // row-major K x N
  gespmm::CheckRows cr;
  int N = 0;

  void row(const char* method, const char* status, double med = NAN, double cv = NAN) {
    if (std::isfinite(med)) std::fprintf(csv, "%s,%d,%s,%.6g,%.6g,%s,%s,\"%s\"\n", matrix_name.c_str(), N, method, med, cv, status,
                                         ver.c_str(), dev_name.c_str());
    else std::fprintf(csv, "%s,%d,%s,,,%s,%s,\"%s\"\n", matrix_name.c_str(), N, method, status, ver.c_str(), dev_name.c_str());
    std::fflush(csv);
  }

  // Poison C, run `first` once, copy the checked rows back, compare with the fp64 reference. col_major_C: C is M x N
  // column-major (csrmm2); else row-major.
  bool check(const std::function<cusparseStatus_t()>& first, bool col_major_C, bool* unsupported) {
    const size_t cn = size_t(A.M) * N;
    CK(cudaMemset(d.C, 0xFF, cn * sizeof(float)));  // NaN
    cusparseStatus_t s = first();
    CK(cudaDeviceSynchronize());
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      std::fprintf(stderr, "CUDA error %s after first launch (aborting)\n", cudaGetErrorString(ce));
      std::exit(3);
    }
    if (s != CUSPARSE_STATUS_SUCCESS) {
      std::fprintf(stderr, "  cuSPARSE status %d on first launch -> unsupported\n", int(s));
      *unsupported = true;
      return false;
    }
    std::vector<float> hC(cn), hR;
    CK(cudaMemcpy(hC.data(), d.C, cn * sizeof(float), cudaMemcpyDeviceToHost));
    const float* cmp = hC.data();
    if (col_major_C) {  // rebuild the checked rows as row-major
      hR.assign(cn, 0.0f);
      for (int i : cr.rows)
        for (int j = 0; j < N; ++j) hR[size_t(i) * N + j] = hC[size_t(j) * A.M + i];
      cmp = hR.data();
    }
    const gespmm::Validation v = gespmm::validate_spmm(A, B.data(), cmp, N, cr);
    return v.ok;
  }

  void run(const char* method, bool col_major_C, const std::function<cusparseStatus_t()>& launch) {
    bool unsupported = false;
    if (!check(launch, col_major_C, &unsupported)) {
      row(method, unsupported ? "unsupported" : "wrong");
      std::fprintf(stderr, "N=%-4d %-18s %s\n", N, method, unsupported ? "unsupported" : "WRONG");
      return;
    }
    const Stat st = time_launches([&] { CKS(launch()); }, o);
    row(method, "ok", st.med, st.cv);
    std::fprintf(stderr, "N=%-4d %-18s %9.4f ms cv %4.1f%%\n", N, method, st.med, 100 * st.cv);
  }
};

}  // namespace

int main(int argc, char** argv) {
  const Options o = parse(argc, argv);

  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  int dev = 0;
  if (!o.device_name.empty()) {
    dev = -1;
    for (int i = 0; i < ndev; ++i) {
      cudaDeviceProp p;
      CK(cudaGetDeviceProperties(&p, i));
      if (std::string(p.name).find(o.device_name) != std::string::npos) {
        dev = i;
        break;
      }
    }
    if (dev < 0) {
      std::fprintf(stderr, "no GPU whose name contains '%s'\n", o.device_name.c_str());
      return 2;
    }
  }
  CK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));

  cusparseHandle_t h;
  CKS(cusparseCreate(&h));
  int vint = 0;
  CKS(cusparseGetVersion(h, &vint));
  const std::string ver = version_string(vint);
  std::fprintf(stderr, "device %s, cuSPARSE %s (header %d.%d, CSR_ALG3 %s)\n", prop.name, ver.c_str(), int(CUSPARSE_VER_MAJOR),
               int(CUSPARSE_VER_MINOR), XE_HAVE_ALG3 ? "on" : "off");

  Csr A;
  try {
    A = gespmm::load_csrbin(o.matrix);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
  std::string name = o.matrix;
  if (size_t p = name.find_last_of('/'); p != std::string::npos) name = name.substr(p + 1);
  if (size_t p = name.rfind(".csrbin"); p != std::string::npos) name = name.substr(0, p);

  FILE* csv = std::fopen(o.out.c_str(), "w");
  if (!csv) {
    std::fprintf(stderr, "cannot write %s\n", o.out.c_str());
    return 2;
  }
  std::fprintf(csv, "matrix,N,method,time_ms_med,time_cv,status,cusparse_version,device\n");

  cusparseMatDescr_t descr;
  CKS(cusparseCreateMatDescr(&descr));
  CKS(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
  CKS(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));

  Ctx c{o, A, name, ver, prop.name, csv, h, descr, Dev{}, {}, {}, 0};
  CK(cudaMalloc(&c.d.rowptr, A.rowptr.size() * sizeof(int)));
  CK(cudaMalloc(&c.d.colind, std::max<size_t>(A.nnz, 1) * sizeof(int)));
  CK(cudaMalloc(&c.d.val, std::max<size_t>(A.nnz, 1) * sizeof(float)));
  CK(cudaMemcpy(c.d.rowptr, A.rowptr.data(), A.rowptr.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(c.d.colind, A.colind.data(), A.nnz * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(c.d.val, A.val.data(), A.nnz * sizeof(float), cudaMemcpyHostToDevice));

  const float alpha = 1.0f, beta = 0.0f;
  const char* kMethods[] = {"csrmm2_nn", "csrmm2_nt", "spmm11_default", "spmm11_csr_alg1", "spmm11_csr_alg2", "spmm11_csr_alg3"};

  for (int N : o.Ns) {
    c.N = N;
    const size_t bn = size_t(A.K) * N, cn = size_t(A.M) * N;
    c.B = gespmm::make_dense(size_t(A.K), size_t(N));
    c.cr = gespmm::select_check_rows(A, N);
    // Column-major copy of B for csrmm2_nn: Bcm[j * K + k] = B[k * N + j].
    std::vector<float> bcm(bn);
    for (int k = 0; k < A.K; ++k)
      for (int j = 0; j < N; ++j) bcm[size_t(j) * A.K + k] = c.B[size_t(k) * N + j];

    cudaError_t e1 = cudaMalloc(&c.d.Brm, bn * sizeof(float));
    cudaError_t e2 = e1 == cudaSuccess ? cudaMalloc(&c.d.Bcm, bn * sizeof(float)) : e1;
    cudaError_t e3 = e2 == cudaSuccess ? cudaMalloc(&c.d.C, cn * sizeof(float)) : e2;
    if (e3 != cudaSuccess) {
      cudaGetLastError();
      std::fprintf(stderr, "N=%d: device allocation failed (%s), skipped\n", N, cudaGetErrorString(e3));
      for (const char* m : kMethods) c.row(m, "skipped_oom");
      cudaFree(c.d.Brm), cudaFree(c.d.Bcm), cudaFree(c.d.C);
      c.d.Brm = c.d.Bcm = c.d.C = nullptr;
      cudaGetLastError();
      continue;
    }
    CK(cudaMemcpy(c.d.Brm, c.B.data(), bn * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.d.Bcm, bcm.data(), bn * sizeof(float), cudaMemcpyHostToDevice));
    bcm.clear();
    bcm.shrink_to_fit();

    // (1) csrmm2, B column-major (ldb = K), C column-major (ldc = M).
    c.run("csrmm2_nn", true, [&] {
      return cusparseScsrmm2(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, A.M, N, A.K, int(A.nnz), &alpha, descr,
                             c.d.val, c.d.rowptr, c.d.colind, c.d.Bcm, A.K, &beta, c.d.C, A.M);
    });
    // (2) csrmm2 with opB = T: B is the row-major K x N array, seen as a column-major N x K matrix (ldb = N).
    c.run("csrmm2_nt", true, [&] {
      return cusparseScsrmm2(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, A.M, N, A.K, int(A.nnz), &alpha, descr,
                             c.d.val, c.d.rowptr, c.d.colind, c.d.Brm, N, &beta, c.d.C, A.M);
    });

    // (3) generic SpMM, row-major B and C, one buffer per algorithm.
    struct Alg {
      cusparseSpMMAlg_t alg;
      const char* name;
    };
    std::vector<Alg> algs = {{CUSPARSE_SPMM_ALG_DEFAULT, "spmm11_default"},
                             {CUSPARSE_SPMM_CSR_ALG1, "spmm11_csr_alg1"},
                             {CUSPARSE_SPMM_CSR_ALG2, "spmm11_csr_alg2"}};
#if XE_HAVE_ALG3
    algs.push_back({CUSPARSE_SPMM_CSR_ALG3, "spmm11_csr_alg3"});
#endif
    for (const Alg& a : algs) {
      cusparseSpMatDescr_t sA = nullptr;
      cusparseDnMatDescr_t dB = nullptr, dC = nullptr;
      void* buf = nullptr;
      size_t bytes = 0;
      cusparseStatus_t s = cusparseCreateCsr(&sA, A.M, A.K, A.nnz, c.d.rowptr, c.d.colind, c.d.val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
      if (s == CUSPARSE_STATUS_SUCCESS) s = cusparseCreateDnMat(&dB, A.K, N, N, c.d.Brm, CUDA_R_32F, CUSPARSE_ORDER_ROW);
      if (s == CUSPARSE_STATUS_SUCCESS) s = cusparseCreateDnMat(&dC, A.M, N, N, c.d.C, CUDA_R_32F, CUSPARSE_ORDER_ROW);
      if (s == CUSPARSE_STATUS_SUCCESS)
        s = cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, sA, dB, &beta, dC,
                                    CUDA_R_32F, a.alg, &bytes);
      if (s == CUSPARSE_STATUS_SUCCESS && cudaMalloc(&buf, std::max<size_t>(bytes, 1)) != cudaSuccess) {
        cudaGetLastError();
        buf = nullptr;
        s = CUSPARSE_STATUS_ALLOC_FAILED;
      }
#if XE_HAVE_ALG3
      if (s == CUSPARSE_STATUS_SUCCESS && a.alg == CUSPARSE_SPMM_CSR_ALG3)
        s = cusparseSpMM_preprocess(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, sA, dB, &beta, dC,
                                    CUDA_R_32F, a.alg, buf);
#endif
      if (s != CUSPARSE_STATUS_SUCCESS) {
        std::fprintf(stderr, "N=%-4d %-18s setup status %d -> unsupported\n", N, a.name, int(s));
        c.row(a.name, "unsupported");
      } else {
        c.run(a.name, false, [&] {
          return cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, sA, dB, &beta, dC, CUDA_R_32F,
                              a.alg, buf);
        });
      }
      if (buf) CK(cudaFree(buf));
      if (sA) CKS(cusparseDestroySpMat(sA));
      if (dB) CKS(cusparseDestroyDnMat(dB));
      if (dC) CKS(cusparseDestroyDnMat(dC));
    }
#if !XE_HAVE_ALG3
    c.row("spmm11_csr_alg3", "unsupported");  // header has no CSR_ALG3: keep the row set identical
#endif

    CK(cudaFree(c.d.Brm));
    CK(cudaFree(c.d.Bcm));
    CK(cudaFree(c.d.C));
    c.d.Brm = c.d.Bcm = c.d.C = nullptr;
  }

  CK(cudaFree(c.d.rowptr));
  CK(cudaFree(c.d.colind));
  CK(cudaFree(c.d.val));
  CKS(cusparseDestroyMatDescr(descr));
  CKS(cusparseDestroy(h));
  if (std::fclose(csv) != 0) {
    std::fprintf(stderr, "write error on %s\n", o.out.c_str());
    return 1;
  }
  return 0;
}
