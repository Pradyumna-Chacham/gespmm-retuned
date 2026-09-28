// CPU SpMM kernels, compiled three times with different vectorisation flags (see CMakeLists):
//   spmm_avx512.cpp  -> gespmm::cpu::avx512   (-march=$GESPMM_CPU_MARCH -mprefer-vector-width=512)
//   spmm_avx2.cpp    -> gespmm::cpu::avx2     (same, plus -mno-avx512f)
//   spmm_scalar.cpp  -> gespmm::cpu::scalar   (-fno-tree-vectorize, and GESPMM_NO_SIMD drops the
//                                              omp simd pragma, which -fopenmp would otherwise honour)
// so the SIMD ablation compares identical source code. Include only from those three files, after
// defining GESPMM_CPU_NS.
//
// C = A * B, row-major, fp32. Output rows are independent, so the parallel kernels need no
// synchronisation. CPU counterparts of the GPU ideas:
//   omp_rows  row-parallel; the OpenMP schedule (static/dynamic/guided, chunk) is the
//             load-balancing knob, the counterpart of the GPU's row-to-warp mapping (H3)
//   blocked   rows processed one column block of NB outputs at a time, so the touched slice of B
//             (K * NB * 4 bytes) stays in L2/L3: the counterpart of CRC's data reuse
#include <omp.h>

#include "csr.hpp"

#ifdef GESPMM_NO_SIMD
#define GESPMM_OMP_SIMD
#else
#define GESPMM_OMP_SIMD _Pragma("omp simd")
#endif

namespace gespmm {
namespace cpu {
namespace GESPMM_CPU_NS {

// One output row, columns [j0, j1).
static inline void row_kernel(const Csr& A, int i, const float* __restrict B, float* __restrict c, int N, int j0,
                              int j1) {
  for (int j = j0; j < j1; ++j) c[j] = 0.0f;
  const int* __restrict col = A.colind.data();
  const float* __restrict val = A.val.data();
  for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
    const float a = val[p];
    const float* __restrict b = B + size_t(col[p]) * N;
    GESPMM_OMP_SIMD
    for (int j = j0; j < j1; ++j) c[j] += a * b[j];
  }
}

// Single thread: the T1 baseline for speedup.
void serial(const Csr& A, const float* B, float* C, int N) {
  for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, 0, N);
}

// Row-parallel with the runtime schedule (set by the caller via omp_set_schedule).
// busy[t] receives thread t's time inside the loop (load-imbalance metric).
void omp_rows(const Csr& A, const float* B, float* C, int N, double* busy) {
#pragma omp parallel
  {
    const double t0 = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
    for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, 0, N);
    busy[omp_get_thread_num()] = omp_get_wtime() - t0;
  }
}

// Column-blocked: all threads sweep the rows for one block of NB output columns, then the next,
// so the B slice for that block is shared through the cache.
void blocked(const Csr& A, const float* B, float* C, int N, int NB, double* busy) {
#pragma omp parallel
  {
    double t = 0;
    for (int j0 = 0; j0 < N; j0 += NB) {
      const int j1 = j0 + NB < N ? j0 + NB : N;
      const double t0 = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
      for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, j0, j1);
      t += omp_get_wtime() - t0;  // this thread's work only; the wait is below
#pragma omp barrier
    }
    busy[omp_get_thread_num()] = t;
  }
}

}  // namespace GESPMM_CPU_NS
}  // namespace cpu
}  // namespace gespmm
