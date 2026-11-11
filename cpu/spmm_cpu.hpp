// CPU SpMM variants (see spmm_kernels.inc) and the MKL baseline, behind one description type.
#pragma once
#include <string>

#include "csr.hpp"

namespace gespmm {
namespace cpu {

#define GESPMM_DECLARE_FLAVOUR(NS)                                                        \
  namespace NS {                                                                          \
  void serial(const Csr& A, const float* B, float* C, int N, int pf);                          \
  void omp_rows(const Csr& A, const float* B, float* C, int N, double* busy, int pf);     \
  void blocked(const Csr& A, const float* B, float* C, int N, int NB, double* busy, int pf); \
  void omp_merge(const Csr& A, const float* B, float* C, int N, double* busy, int pf, int k); \
  }
GESPMM_DECLARE_FLAVOUR(avx512)
GESPMM_DECLARE_FLAVOUR(avx2)
GESPMM_DECLARE_FLAVOUR(scalar)
#undef GESPMM_DECLARE_FLAVOUR

enum class Algo { Serial, OmpRows, Blocked, Merge, Mkl };

// One CPU configuration. Label grammar (bench_cpu --variants):
//   serial[@simd]                  single thread
//   omp:<sched>:<chunk>[+pf<D>][@simd]     row-parallel; sched = static|dynamic|guided; chunk 0 = default
//   blk<NB>:<sched>:<chunk>[+pf<D>][@simd] column-blocked
//   merge[:<k>][+pf<D>][@simd]     merge path: equal work per thread, long rows shared (D-159);
//                                  k > 1: k segments per thread, dynamic schedule (B2d)
// +pf<D>: prefetch the B row of the nonzero D ahead (B2a); not allowed on serial / mkl.
//   mkl                            Intel MKL mkl_sparse_s_mm (vendor baseline)
// simd = 512 (AVX-512, default) | 256 (AVX2) | 0 (scalar, vectorisation disabled)
struct CpuConfig {
  Algo algo = Algo::OmpRows;
  std::string sched = "static";
  int chunk = 0;
  int nb = 0;
  int simd = 512;
  int pf = 0;  // prefetch distance in nonzeros, 0 = off
  int k = 1;   // merge: segments per thread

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
bool mkl_prepare(const Csr& A, int N, double* preprocess_ms);
void mkl_release();

}  // namespace cpu
}  // namespace gespmm
