// CPU SpMM variants (see spmm_kernels.inc) and the MKL baseline, behind one description type.
#pragma once
#include <string>

#include "csr.hpp"

namespace gespmm {
namespace cpu {

#define GESPMM_DECLARE_FLAVOUR(NS)                                                        \
  namespace NS {                                                                          \
  void serial(const Csr& A, const float* B, float* C, int N, int pf);                          \
  void omp_rows(const Csr& A, const float* B, float* C, int N, double* busy, int pf, int pk); \
  void blocked(const Csr& A, const float* B, float* C, int N, int NB, double* busy, int pf); \
  void omp_merge(const Csr& A, const float* B, float* C, int N, double* busy, int pf, int k, int pk); \
  }
GESPMM_DECLARE_FLAVOUR(avx512)
GESPMM_DECLARE_FLAVOUR(avx2)
GESPMM_DECLARE_FLAVOUR(scalar)
#undef GESPMM_DECLARE_FLAVOUR

enum class Algo { Serial, OmpRows, Blocked, Merge, Mkl, Aocl };

// One CPU configuration. Label grammar (bench_cpu --variants):
//   serial[@simd]                  single thread
//   omp:<sched>:<chunk>[+pf<D>][+pk<R>][@simd]     row-parallel; sched = static|dynamic|guided; chunk 0 = default
//   blk<NB>:<sched>:<chunk>[+pf<D>][@simd] column-blocked
//   merge[:<k>][+pf<D>][+pk<R>][@simd]     merge path: equal work per thread, long rows shared (D-159);
//                                  k > 1: k segments per thread, dynamic schedule (B2d)
// +pf<D>: prefetch the B row of the nonzero D ahead (B2a); not allowed on serial / mkl.
// +pk<R>: short-row packing (B2b), R in {0, 1, 2, 4}; only on omp:* and merge, and only acts at N = 16 / 32
//   Default is +pk4 (D-179, not printed in labels); +pk0 selects the old per-row path (bit-identical to the
//   pre-pk labels) and is printed. Serial, blk* and mkl have no pk.
//   (any other N runs the base code). Rows shorter than 8 use one accumulator set; R > 1 also takes groups
//   of R short rows together (omp: the schedule chunk then counts groups of R rows). Sums in nonzero
//   order, so results differ from the base labels in the last bits. Labels write +pf before +pk.
//   mkl[+col][+mem0|+mem1][+ord][+h<n>]   Intel MKL mkl_sparse_s_mm (vendor baseline); suffixes (C3), printed in
//                                  this order, parsed in any order, each at most once:
//     +col      B and C column-major (ldb = K, ldc = M); the timed call excludes any transpose
//     +mem0/+mem1  mkl_sparse_set_memory_hint NONE / AGGRESSIVE before optimize (default: none called)
//     +ord      mkl_sparse_order after create
//     +h<n>     expected_calls = n in mkl_sparse_set_mm_hint (default 100, printed as no suffix); +h0 skips the hint
//   aocl                           AMD AOCL-Sparse aoclsparse_scsrmm (vendor baseline, C2); no suffixes
// simd = 512 (AVX-512, default) | 256 (AVX2) | 0 (scalar, vectorisation disabled)
struct CpuConfig {
  Algo algo = Algo::OmpRows;
  std::string sched = "static";
  int chunk = 0;
  int nb = 0;
  int simd = 512;
  int pf = 0;  // prefetch distance in nonzeros, 0 = off
  int k = 1;   // merge: segments per thread
  int pk = 4;  // short-row packing group size R (1, 2, 4), 0 = off; 4 default on omp/merge, 0 elsewhere
  int mkl_col = 0, mkl_mem = -1, mkl_ord = 0, mkl_hint = 100;  // MKL only; mem -1 = no memory hint

  std::string label() const;
};

// Parses one label; throws std::runtime_error on bad input.
CpuConfig parse_cpu_config(const std::string& s);

// Runs one multiply with the current OpenMP thread count. busy (size >= threads) gets per-thread
// work time for the parallel kernels. For MKL, `prepare` must have been called for this (A, N).
void run_config(const CpuConfig& c, const Csr& A, const float* B, float* C, int N, double* busy);

// MKL: handle creation + mm hint + mkl_sparse_optimize, timed (the preprocessing cost). Returns
// false when MKL is not compiled in or rejects the matrix.
bool mkl_available();
bool mkl_prepare(const Csr& A, int N, double* preprocess_ms);  // plain `mkl`
// With the MKL options of `c`; B is only read for +col (copied to a column-major buffer, outside preprocess_ms).
bool mkl_prepare(const Csr& A, int N, double* preprocess_ms, const CpuConfig& c, const float* B);
// +col only: copies the column-major result of the last run_config into row-major C (no-op otherwise).
void mkl_fetch(float* C, int M, int N);
void mkl_release();

// AOCL-Sparse: handle + descriptor + optimize, timed. False when not compiled in or on failure.
bool aocl_available();
bool aocl_prepare(const Csr& A, int N, double* preprocess_ms);
void aocl_release();
const char* aocl_version();  // "none" when not compiled in

}  // namespace cpu
}  // namespace gespmm
