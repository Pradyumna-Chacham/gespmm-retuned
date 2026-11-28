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

#include <cstdint>
#include <cstring>
#include <vector>

#include "csr.hpp"
#include "merge_path.hpp"
#include "spmm_cpu.hpp"

// Non-temporal stores (O1) need AVX-512 intrinsics: only the avx512 flavour has them. The avx2 flavour (-mno-avx512f)
// and the scalar one (GESPMM_NO_SIMD) write C with normal stores, whatever Tune::nt says.
#if defined(__AVX512F__) && !defined(GESPMM_NO_SIMD)
#include <immintrin.h>
#define GESPMM_NT_AVX512 1
#endif

#ifdef GESPMM_NO_SIMD
#define GESPMM_OMP_SIMD
#else
#define GESPMM_OMP_SIMD _Pragma("omp simd")
#endif

namespace gespmm {
namespace cpu {
namespace GESPMM_CPU_NS {

// B element loads: fp32 B as is; bf16 B (O6, stored as uint16) widened by a 16-bit shift, so FMAs stay fp32.
static inline float ldb(float x) { return x; }
static inline float ldb(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

// Prefetch with the target level of Tune::pf_t (2 = prefetcht2, the original +pf code; 1 = t1; 0 = t0).
static inline void pf_touch(const void* p, int level) {
  if (level == 0) __builtin_prefetch(p, 0, 3);
  else if (level == 1) __builtin_prefetch(p, 0, 2);
  else __builtin_prefetch(p, 0, 1);
}

// Writes (or, for K-panels after the first, adds) T accumulated outputs to c. NT: a full 64-byte aligned tile goes out
// with streaming stores (O1); any other tile, and every accumulating one, with normal stores.
template <int T>
static inline void store_tile(float* __restrict c, const float* __restrict a, const Tune& tn) {
  if (tn.accum) {
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) c[j] += a[j];
    return;
  }
#ifdef GESPMM_NT_AVX512
  if (tn.nt && T % 16 == 0 && (reinterpret_cast<uintptr_t>(c) & 63) == 0) {
    for (int v = 0; v < T; v += 16) _mm512_stream_ps(c + v, _mm512_loadu_ps(a + v));
    return;
  }
#endif
  GESPMM_OMP_SIMD
  for (int j = 0; j < T; ++j) c[j] = a[j];
}

// Streaming stores are weakly ordered: each thread fences before its parallel region ends, so the barrier publishes them.
static inline void nt_fence(const Tune& tn) {
#ifdef GESPMM_NT_AVX512
  if (tn.nt) _mm_sfence();
#else
  (void)tn;
#endif
}

// T output columns [j0, j0 + T) of one row, accumulated in local arrays: with T a compile-time
// constant the compiler keeps them in vector registers for the whole row and stores once, instead of
// loading and storing c for every nonzero (D-153). Consecutive nonzeros go to U independent
// accumulators, combined at the end, so each FMA doesn't wait for the previous nonzero's (D-156): at
// N = 16 a row is one vector and a single accumulator is a pure latency chain. U = 2 for the 64-wide
// tile keeps 2 x 64 floats inside AVX2's 16 registers. The CPU counterpart of the GPU kernel's
// per-thread accumulators.
//
// PF (B2a, label +pf<D>): before using nonzero p, prefetch the B row of nonzero p + D (when p + D < hi),
// to hide the latency of the gather. D is a runtime argument; PF = false compiles the prefetch away.
template <int T, bool PF, typename BT>
static inline void row_tile(const int* __restrict col, const float* __restrict val, int lo, int hi,
                            const BT* __restrict B, float* __restrict c, int N, int j0, const Tune& tn) {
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
      if (PF && p + u + tn.pf < hi) pf_touch(B + size_t(col[p + u + tn.pf]) * N + j0, tn.pf_t);
      const float a = val[p + u];
      const BT* __restrict b = B + size_t(col[p + u]) * N + j0;
      GESPMM_OMP_SIMD
      for (int j = 0; j < T; ++j) acc[u][j] += a * ldb(b[j]);
    }
  }
  for (; p < hi; ++p) {
    if (PF && p + tn.pf < hi) pf_touch(B + size_t(col[p + tn.pf]) * N + j0, tn.pf_t);
    const float a = val[p];
    const BT* __restrict b = B + size_t(col[p]) * N + j0;
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[0][j] += a * ldb(b[j]);
  }
#pragma GCC unroll 4
  for (int u = 1; u < U; ++u) {
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[0][j] += acc[u][j];
  }
  store_tile<T>(c + j0, acc[0], tn);
}

// The nonzeros [lo, hi) of one output row, columns [j0, j1): 64-wide tiles, then 32 / 16 / 8, then a
// scalar remainder. Writes c[j0, j1) with "=" (an empty range writes zeros); with tn.accum it adds instead, and an
// empty range does nothing.
template <bool PF, typename BT>
static inline void range_kernel(const int* __restrict col, const float* __restrict val, int lo, int hi,
                                const BT* __restrict B, float* __restrict c, int N, int j0, int j1, const Tune& tn) {
  if (tn.accum && lo == hi) return;
  int j = j0;
  for (; j + 64 <= j1; j += 64) row_tile<64, PF>(col, val, lo, hi, B, c, N, j, tn);
  if (j + 32 <= j1) { row_tile<32, PF>(col, val, lo, hi, B, c, N, j, tn); j += 32; }
  if (j + 16 <= j1) { row_tile<16, PF>(col, val, lo, hi, B, c, N, j, tn); j += 16; }
  if (j + 8 <= j1) { row_tile<8, PF>(col, val, lo, hi, B, c, N, j, tn); j += 8; }
  for (; j < j1; ++j) {
    float s = 0.0f;
    for (int p = lo; p < hi; ++p) s += val[p] * ldb(B[size_t(col[p]) * N + j]);
    c[j] = tn.accum ? c[j] + s : s;
  }
}

// Runtime pf (0 = off) to the compile-time PF.
template <typename BT>
static inline void range_dispatch(const int* __restrict col, const float* __restrict val, int lo, int hi,
                                  const BT* __restrict B, float* __restrict c, int N, int j0, int j1, const Tune& tn) {
  if (tn.pf > 0) range_kernel<true>(col, val, lo, hi, B, c, N, j0, j1, tn);
  else range_kernel<false>(col, val, lo, hi, B, c, N, j0, j1, tn);
}

// One output row, columns [j0, j1).
template <typename BT>
static inline void row_kernel(const Csr& A, int i, const BT* __restrict B, float* __restrict c, int N, int j0,
                              int j1, const Tune& tn) {
  range_dispatch(A.colind.data(), A.val.data(), A.rowptr[i], A.rowptr[i + 1], B, c, N, j0, j1, tn);
}

// ---- B2b short-row packing (label +pk<R>; N in {16, 32} only) --------------------------------------
// Everything below is reached only through omp_rows / omp_merge when pk > 0 and N is 16 or 32; labels
// without +pk never touch it. T = N is a compile-time constant, so there is no tile cascade; R and PF
// are compile-time too, so no branch on them remains in the row loop.
constexpr int kShortLen = 8;  // 2 * U (U = 4 for T <= 32): rows shorter than this take the short path

// One short row: a single accumulator, nonzero order (zero 1 set, FMA per nonzero, store).
template <int T, bool PF, typename BT>
static inline void row_short(const int* __restrict col, const float* __restrict val, int lo, int hi,
                             const BT* __restrict B, float* __restrict c, int N, const Tune& tn) {
  float acc[T];
  GESPMM_OMP_SIMD
  for (int j = 0; j < T; ++j) acc[j] = 0.0f;
  for (int p = lo; p < hi; ++p) {
    if (PF && p + tn.pf < hi) pf_touch(B + size_t(col[p + tn.pf]) * N, tn.pf_t);
    const float a = val[p];
    const BT* __restrict b = B + size_t(col[p]) * N;
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[j] += a * ldb(b[j]);
  }
  store_tile<T>(c, acc, tn);
}

// One row, T = N: short rows take row_short, longer ones the unrolled row_tile.
template <int T, bool PF, typename BT>
static inline void row_direct(const int* __restrict col, const float* __restrict val, int lo, int hi,
                              const BT* __restrict B, float* __restrict c, int N, const Tune& tn) {
  if (tn.accum && lo == hi) return;
  if (hi - lo < kShortLen) row_short<T, PF>(col, val, lo, hi, B, c, N, tn);
  else row_tile<T, PF>(col, val, lo, hi, B, c, N, 0, tn);
}

// R consecutive rows i0 .. i0 + R - 1, all short: R accumulator sets, the first min_len nonzeros of all
// rows interleaved (independent FMA chains across rows), then each row's remainder, then R stores.
template <int T, int R, bool PF, typename BT>
static inline void rows_packed(const int* __restrict rowptr, const int* __restrict col, const float* __restrict val,
                               const BT* __restrict B, float* __restrict C, int N, int i0, const Tune& tn) {
  float acc[R][T];
  int lo[R], hi[R];
  int min_len = kShortLen;
  for (int r = 0; r < R; ++r) {
    lo[r] = rowptr[i0 + r];
    hi[r] = rowptr[i0 + r + 1];
    if (hi[r] - lo[r] < min_len) min_len = hi[r] - lo[r];
    GESPMM_OMP_SIMD
    for (int j = 0; j < T; ++j) acc[r][j] = 0.0f;
  }
  for (int k = 0; k < min_len; ++k) {
#pragma GCC unroll 4
    for (int r = 0; r < R; ++r) {
      const int p = lo[r] + k;
      if (PF && p + tn.pf < hi[r]) pf_touch(B + size_t(col[p + tn.pf]) * N, tn.pf_t);
      const float a = val[p];
      const BT* __restrict b = B + size_t(col[p]) * N;
      GESPMM_OMP_SIMD
      for (int j = 0; j < T; ++j) acc[r][j] += a * ldb(b[j]);
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < R; ++r) {
    for (int p = lo[r] + min_len; p < hi[r]; ++p) {
      if (PF && p + tn.pf < hi[r]) pf_touch(B + size_t(col[p + tn.pf]) * N, tn.pf_t);
      const float a = val[p];
      const BT* __restrict b = B + size_t(col[p]) * N;
      GESPMM_OMP_SIMD
      for (int j = 0; j < T; ++j) acc[r][j] += a * ldb(b[j]);
    }
    store_tile<T>(C + size_t(i0 + r) * N, acc[r], tn);
  }
}

// Rows [i0, i1) (i1 - i0 <= R): packed when it is a full group of short rows, else row by row.
template <int T, int R, bool PF, typename BT>
static inline void group_rows(const int* __restrict rowptr, const int* __restrict col, const float* __restrict val,
                              const BT* __restrict B, float* __restrict C, int N, int i0, int i1, const Tune& tn) {
  if (R > 1 && i1 - i0 == R) {
    bool all_short = true;
    for (int r = 0; r < R; ++r) all_short &= (rowptr[i0 + r + 1] - rowptr[i0 + r] < kShortLen);
    if (all_short) {
      rows_packed<T, R, PF>(rowptr, col, val, B, C, N, i0, tn);
      return;
    }
  }
  for (int i = i0; i < i1; ++i)
    row_direct<T, PF>(col, val, rowptr[i], rowptr[i + 1], B, C + size_t(i) * N, N, tn);
}

// omp_rows with packing: the loop runs over ceil(M / R) groups under schedule(runtime), so a dynamic
// chunk of 64 means 64 groups (64 * R rows).
template <int T, int R, bool PF, typename BT>
static void omp_rows_pk(const Csr& A, const BT* B, float* C, int N, double* busy, const Tune& tn) {
  const int M = A.M, G = (M + R - 1) / R;
  const int* rowptr = A.rowptr.data();
#pragma omp parallel
  {
    const double t0 = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
    for (int g = 0; g < G; ++g) {
      const int i0 = g * R, i1 = i0 + R < M ? i0 + R : M;
      group_rows<T, R, PF>(rowptr, A.colind.data(), A.val.data(), B, C, N, i0, i1, tn);
    }
    nt_fence(tn);
    busy[omp_get_thread_num()] = omp_get_wtime() - t0;
  }
}

// merge: the owned rows [r0, r1) of one segment; row r0 starts at nonzero lo0 (owned_lo), the rest at rowptr.
template <int T, int R, bool PF, typename BT>
static void merge_rows_pk(const Csr& A, const BT* B, float* C, int N, int r0, int r1, int lo0, const Tune& tn) {
  const int* rowptr = A.rowptr.data();
  if (r0 >= r1) return;
  row_direct<T, PF>(A.colind.data(), A.val.data(), lo0, rowptr[r0 + 1], B, C + size_t(r0) * N, N, tn);
  for (int i = r0 + 1; i < r1; i += R)
    group_rows<T, R, PF>(rowptr, A.colind.data(), A.val.data(), B, C, N, i, i + R < r1 ? i + R : r1, tn);
}

template <typename BT>
using OmpRowsPkFn = void (*)(const Csr&, const BT*, float*, int, double*, const Tune&);
template <typename BT>
using MergeRowsPkFn = void (*)(const Csr&, const BT*, float*, int, int, int, int, const Tune&);

// Runtime (N, pf, pk) to the template instance; nullptr = not active (pk == 0 or N not in {16, 32}).
#define GESPMM_PK_PICK(FN, T, PF) (R == 1 ? &FN<T, 1, PF, BT> : R == 2 ? &FN<T, 2, PF, BT> : &FN<T, 4, PF, BT>)
#define GESPMM_PK_TABLE(FN, FNTYPE, NAME)                                                          \
  template <typename BT>                                                                           \
  static FNTYPE<BT> NAME(int N, const Tune& tn) {                                                  \
    const int R = tn.pk;                                                                           \
    const bool pf = tn.pf > 0;                                                                     \
    if (R <= 0 || (N != 16 && N != 32)) return nullptr;                                            \
    if (N == 16) return pf ? GESPMM_PK_PICK(FN, 16, true) : GESPMM_PK_PICK(FN, 16, false);         \
    return pf ? GESPMM_PK_PICK(FN, 32, true) : GESPMM_PK_PICK(FN, 32, false);                      \
  }
GESPMM_PK_TABLE(omp_rows_pk, OmpRowsPkFn, omp_rows_pk_fn)
GESPMM_PK_TABLE(merge_rows_pk, MergeRowsPkFn, merge_rows_pk_fn)
#undef GESPMM_PK_TABLE
#undef GESPMM_PK_PICK

// Single thread: the T1 baseline for speedup.
void serial(const Csr& A, const float* B, float* C, int N, const Tune& tn) {
  for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, 0, N, tn);
}

// Row-parallel with the runtime schedule (set by the caller via omp_set_schedule).
// busy[t] receives thread t's time inside the loop (load-imbalance metric).
template <typename BT>
static void omp_rows_t(const Csr& A, const BT* B, float* C, int N, double* busy, const Tune& tn) {
  if (const OmpRowsPkFn<BT> fn = omp_rows_pk_fn<BT>(N, tn)) {  // B2b: decided once, outside the row loop
    fn(A, B, C, N, busy, tn);
    return;
  }
#pragma omp parallel
  {
    const double t0 = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
    for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, 0, N, tn);
    nt_fence(tn);
    busy[omp_get_thread_num()] = omp_get_wtime() - t0;
  }
}
void omp_rows(const Csr& A, const float* B, float* C, int N, double* busy, const Tune& tn) {
  omp_rows_t(A, B, C, N, busy, tn);
}
void omp_rows(const Csr& A, const uint16_t* B, float* C, int N, double* busy, const Tune& tn) {
  omp_rows_t(A, B, C, N, busy, tn);
}

// Column-blocked: all threads sweep the rows for one block of NB output columns, then the next,
// so the B slice for that block is shared through the cache.
void blocked(const Csr& A, const float* B, float* C, int N, int NB, double* busy, const Tune& tn) {
#pragma omp parallel
  {
    double t = 0;
    for (int j0 = 0; j0 < N; j0 += NB) {
      const int j1 = j0 + NB < N ? j0 + NB : N;
      const double t0 = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
      for (int i = 0; i < A.M; ++i) row_kernel(A, i, B, C + size_t(i) * N, N, j0, j1, tn);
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
// k > 1 (B2d, label merge:<k>): S = k * threads segments handed out by `omp for schedule(dynamic,1)`, so a
// thread that finishes early takes another segment; the fix-up is still in segment order. k = 1 is the
// original one-segment-per-thread path.
template <typename BT>
static void omp_merge_t(const Csr& A, const BT* B, float* C, int N, double* busy, int k, const Tune& tn) {
  const MergeRowsPkFn<BT> pkfn = merge_rows_pk_fn<BT>(N, tn);  // nullptr: base row loop
  Tune tc = tn;  // carries are plain partial sums in a scratch buffer: no streaming, no accumulate
  tc.nt = false;
  tc.accum = false;
  const int nt = omp_get_max_threads();
  const int S = k > 1 ? k * nt : nt;
  const int M = A.M, nnz = int(A.nnz);
  const int* rowptr = A.rowptr.data();
  std::vector<float> carry(size_t(S) * N);
  std::vector<int> carry_row(size_t(S), -1);
  auto segment = [&](int s) {
    const merge::Coord c0 = merge::search(merge::segment_start(s, S, M, nnz), rowptr, M, nnz);
    const merge::Coord c1 = merge::search(merge::segment_start(s + 1, S, M, nnz), rowptr, M, nnz);
    if (pkfn) pkfn(A, B, C, N, c0.row, c1.row, merge::owned_lo(c0.row, c0, rowptr), tn);
    else
      for (int r = c0.row; r < c1.row; ++r)
        range_dispatch(A.colind.data(), A.val.data(), merge::owned_lo(r, c0, rowptr), rowptr[r + 1], B,
                       C + size_t(r) * N, N, 0, N, tn);
    if (c1.row < M) {
      const int lo = merge::carry_lo(c0, c1, rowptr);
      if (lo < c1.nz) {
        range_dispatch(A.colind.data(), A.val.data(), lo, c1.nz, B, carry.data() + size_t(s) * N, N, 0, N, tc);
        carry_row[size_t(s)] = c1.row;
      }
    }
  };
#pragma omp parallel num_threads(nt)
  {
    const double t0 = omp_get_wtime();
    if (k > 1) {
#pragma omp for schedule(dynamic, 1) nowait
      for (int s = 0; s < S; ++s) segment(s);
    } else {
      segment(omp_get_thread_num());
    }
    nt_fence(tn);
    busy[omp_get_thread_num()] = omp_get_wtime() - t0;
  }
  for (int s = 0; s < S; ++s) {  // fix-up, in segment order
    if (carry_row[size_t(s)] < 0) continue;
    float* __restrict c = C + size_t(carry_row[size_t(s)]) * N;
    const float* __restrict p = carry.data() + size_t(s) * N;
    GESPMM_OMP_SIMD
    for (int j = 0; j < N; ++j) c[j] += p[j];
  }
}
void omp_merge(const Csr& A, const float* B, float* C, int N, double* busy, int k, const Tune& tn) {
  omp_merge_t(A, B, C, N, busy, k, tn);
}
void omp_merge(const Csr& A, const uint16_t* B, float* C, int N, double* busy, int k, const Tune& tn) {
  omp_merge_t(A, B, C, N, busy, k, tn);
}

}  // namespace GESPMM_CPU_NS
}  // namespace cpu
}  // namespace gespmm
