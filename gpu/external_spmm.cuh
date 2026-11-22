// External GPU SpMM baselines (G11): dgSPARSE (the GE-SpMM authors' follow-up kernels) and Sputnik (Gale et al., SC20).
// Each part exists only when CMake got the library (GESPMM_DGSPARSE_DIR / GESPMM_SPUTNIK_DIR defines
// GESPMM_HAVE_DGSPARSE / GESPMM_HAVE_SPUTNIK); with neither, this header is empty.
//
// dgSPARSE: libgespmm.a must be built with --default-stream per-thread (its kernels launch with <<<g, b>>>, no stream
// argument), so they land on cudaStreamPerThread, the stream every other variant uses. Row-major B and C
// (transpose_BC = true). The two functions/types we need are declared here with the header's extern "C" signatures
// instead of including gespmm.h (whose inline gespmmAlgSel is declared without a definition).
// Sputnik: sputnik::CudaSpmm on row-major B and C, with the rows in descending length order (its row swizzle).
#pragma once
#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

#if GESPMM_HAVE_DGSPARSE
extern "C" {
struct SpMatCsrDescr_t {
  int nrow;
  int ncol;
  int nnz;
  int* indptr;
  int* indices;
  float* data;
};
enum gespmmAlg_t {
  GESPMM_ALG_SEQREDUCE_ROWBALANCE = 0,
  GESPMM_ALG_PARREDUCE_ROWBALANCE,
  GESPMM_ALG_SEQREDUCE_NNZBALANCE,
  GESPMM_ALG_PARREDUCE_NNZBALANCE,
  GESPMM_ALG_SEQREDUCE_ROWBALANCE_NON_TRANSPOSE,
  GESPMM_ALG_PARREDUCE_ROWBALANCE_NON_TRANSPOSE,
  GESPMM_ALG_SEQREDUCE_NNZBALANCE_NON_TRANSPOSE,
  GESPMM_ALG_PARREDUCE_NNZBALANCE_NON_TRANSPOSE,
  GESPMM_ALG_ROWCACHING_ROWBALANCE,
  GESPMM_ALG_ROWCACHING_NNZBALANCE,
  GESPMM_ALG_DEFAULT
};
void gespmmCsrSpMM(const SpMatCsrDescr_t spmatA, float* B, const int N, float* C, bool transpose_BC, gespmmAlg_t alg);
}

namespace gespmm {

struct DgsparseAlg {
  const char* name;
  gespmmAlg_t alg;
};

// The seven algorithms valid with transpose_BC = true (any other value makes the library exit).
inline const DgsparseAlg kDgsparseAlgs[] = {
    {"dgsparse_default", GESPMM_ALG_DEFAULT},
    {"dgsparse_seq_row", GESPMM_ALG_SEQREDUCE_ROWBALANCE},
    {"dgsparse_par_row", GESPMM_ALG_PARREDUCE_ROWBALANCE},
    {"dgsparse_seq_nnz", GESPMM_ALG_SEQREDUCE_NNZBALANCE},
    {"dgsparse_par_nnz", GESPMM_ALG_PARREDUCE_NNZBALANCE},
    {"dgsparse_rc_row", GESPMM_ALG_ROWCACHING_ROWBALANCE},
    {"dgsparse_rc_nnz", GESPMM_ALG_ROWCACHING_NNZBALANCE},
};
inline constexpr int kNumDgsparseAlgs = int(sizeof(kDgsparseAlgs) / sizeof(kDgsparseAlgs[0]));

}  // namespace gespmm
#endif  // GESPMM_HAVE_DGSPARSE

#if GESPMM_HAVE_SPUTNIK
#include "sputnik/spmm/cuda_spmm.h"

namespace gespmm {

// Owns the device row-index buffer (rows in descending order of length, stable), built once per matrix.
struct SputnikSpmm {
  int* d_row_indices = nullptr;
  int M = 0;
  SputnikSpmm() = default;
  SputnikSpmm(const SputnikSpmm&) = delete;
  SputnikSpmm& operator=(const SputnikSpmm&) = delete;
  ~SputnikSpmm() { release(); }

  // Host sort by row length (longest first) + upload; *pre_ms = that time. Returns false if the upload failed.
  bool setup(int m, const int* rowptr, double* pre_ms) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> idx(static_cast<size_t>(m));
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return rowptr[a + 1] - rowptr[a] > rowptr[b + 1] - rowptr[b]; });
    bool ok = cudaMalloc(&d_row_indices, std::max<size_t>(1, idx.size()) * sizeof(int)) == cudaSuccess;
    if (ok && !idx.empty())
      ok = cudaMemcpy(d_row_indices, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) {
      cudaGetLastError();
      release();
    }
    M = m;
    *pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
  }

  cudaError_t launch(int m, int k, int n, int nnz, const int* rowptr, const int* colind, const float* val,
                     const float* B, float* C, cudaStream_t stream) const {
    return sputnik::CudaSpmm(m, k, n, nnz, d_row_indices, val, rowptr, colind, B, C, stream);
  }

  void release() {
    if (d_row_indices) cudaFree(d_row_indices);
    d_row_indices = nullptr;
  }
};

}  // namespace gespmm
#endif  // GESPMM_HAVE_SPUTNIK
