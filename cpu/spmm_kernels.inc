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

#include <vector>

#include "csr.hpp"
#include "merge_path.hpp"

#ifdef GESPMM_NO_SIMD
#define GESPMM_OMP_SIMD
#else
#define GESPMM_OMP_SIMD _Pragma("omp simd")
#endif

namespace gespmm {
namespace cpu {
namespace GESPMM_CPU_NS {

// T output columns [j0, j0 + T) of one row, accumulated in local arrays: with T a compile-time
// constant the compiler keeps them in vector registers for the whole row and stores once, instead of
// loading and storing c for every nonzero (D-153). Consecutive nonzeros go to U independent
// accumulators, combined at the end, so each FMA doesn't wait for the previous nonzero's (D-156): at
// N = 16 a row is one vector and a single accumulator is a pure latency chain. U = 2 for the 64-wide
// tile keeps 2 x 64 floats inside AVX2's 16 registers. The CPU counterpart of the GPU kernel's
// per-thread accumulators.
template <int T>
static inline void row_tile(const int* __restrict col, const float* __restrict val, int lo, int hi,
                            const float* __restrict B, float* __restrict c, int N, int j0) {
  constexpr int U = T >= 64 ? 2 : 4;
  float acc[U][T];
#pragma GCC unroll 4
  for (int u = 0; u < U; ++u) {
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[u][j] = 0.0f;
  }
  int p = lo;
  for (; p + U <= hi; p += U) {
#pragma GCC unroll 4
    for (int u = 0; u < U; ++u) {
      const float a = val[p + u];
      const float* __restrict b = B + size_t(col[p + u]) * N + j0;
      GESPMM_OMP_SIMD
      for (int j = 0; j < T; ++j) acc[u][j] += a * b[j];
    }
  }
  for (; p < hi; ++p) {
    const float a = val[p];
    const float* __restrict b = B + size_t(col[p]) * N + j0;
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[0][j] += a * b[j];
  }
#pragma GCC unroll 4
  for (int u = 1; u < U; ++u) {
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[0][j] += acc[u][j];
  }
  GESPMM_OMP_SIMD
  for (int j = 0; j < T; ++j) c[j0 + j] = acc[0][j];
}

// The nonzeros [lo, hi) of one output row, columns [j0, j1): 64-wide tiles, then 32 / 16 / 8, then a
// scalar remainder. Writes c[j0, j1) with "=" (an empty range writes zeros).
static inline void range_kernel(const int* __restrict col, const float* __restrict val, int lo, int hi,
                                const float* __restrict B, float* __restrict c, int N, int j0, int j1) {
  int j = j0;
  for (; j + 64 <= j1; j += 64) row_tile<64>(col, val, lo, hi, B, c, N, j);
  if (j + 32 <= j1) { row_tile<32>(col, val, lo, hi, B, c, N, j); j += 32; }
  if (j + 16 <= j1) { row_tile<16>(col, val, lo, hi, B, c, N, j); j += 16; }
  if (j + 8 <= j1) { row_tile<8>(col, val, lo, hi, B, c, N, j); j += 8; }
  for (; j < j1; ++j) {
    float s = 0.0f;
    for (int p = lo; p < hi; ++p) s += val[p] * B[size_t(col[p]) * N + j];
    c[j] = s;
  }
}

// One output row, columns [j0, j1).
static inline void row_kernel(const Csr& A, int i, const float* __restrict B, float* __restrict c, int N, int j0,
                              int j1) {
  range_kernel(A.colind.data(), A.val.data(), A.rowptr[i], A.rowptr[i + 1], B, c, N, j0, j1);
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

// Merge path (D-159): the work list of rows and nonzeros (include/merge_path.hpp) is cut into one
// equal segment per thread, so a long row is shared by several threads instead of stalling one. Each
// thread writes the rows that end in its segment and a carry for the row it leaves unfinished; the
// carries are then added in segment order, so the result is the same on every run. The CPU twin of
// the GPU's merge-path kernel; omp_rows with a dynamic schedule balances rows, this balances work.
void omp_merge(const Csr& A, const float* B, float* C, int N, double* busy) {
  const int S = omp_get_max_threads();
  const int M = A.M, nnz = int(A.nnz);
  const int* rowptr = A.rowptr.data();
  std::vector<float> carry(size_t(S) * N);
  std::vector<int> carry_row(size_t(S), -1);
#pragma omp parallel num_threads(S)
  {
    const double t0 = omp_get_wtime();
    const int s = omp_get_thread_num();
    const merge::Coord c0 = merge::search(merge::segment_start(s, S, M, nnz), rowptr, M, nnz);
    const merge::Coord c1 = merge::search(merge::segment_start(s + 1, S, M, nnz), rowptr, M, nnz);
    for (int r = c0.row; r < c1.row; ++r)
      range_kernel(A.colind.data(), A.val.data(), merge::owned_lo(r, c0, rowptr), rowptr[r + 1], B,
                   C + size_t(r) * N, N, 0, N);
    if (c1.row < M) {
      const int lo = merge::carry_lo(c0, c1, rowptr);
      if (lo < c1.nz) {
        range_kernel(A.colind.data(), A.val.data(), lo, c1.nz, B, carry.data() + size_t(s) * N, N, 0, N);
        carry_row[size_t(s)] = c1.row;
      }
    }
    busy[s] = omp_get_wtime() - t0;
  }
  for (int s = 0; s < S; ++s) {  // fix-up, in segment order
    if (carry_row[size_t(s)] < 0) continue;
    float* __restrict c = C + size_t(carry_row[size_t(s)]) * N;
    const float* __restrict p = carry.data() + size_t(s) * N;
    GESPMM_OMP_SIMD
    for (int j = 0; j < N; ++j) c[j] += p[j];
  }
}

}  // namespace GESPMM_CPU_NS
}  // namespace cpu
}  // namespace gespmm
