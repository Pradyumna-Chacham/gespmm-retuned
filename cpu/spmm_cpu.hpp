// CPU SpMM variants (see spmm_kernels.inc) and the MKL baseline, behind one description type.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "csr.hpp"

namespace gespmm {
namespace cpu {

// Per-call knobs the kernels read (built from a CpuConfig by run_config). pf = prefetch distance in nonzeros (0 = off),
// pf_t = prefetch target level (2 = prefetcht2, the original +pf behaviour; 1 = prefetcht1; 0 = prefetcht0), pk = short-row
// packing group (0 = off), nt = non-temporal stores for full 64-byte-aligned C tiles, accum = add into C instead of
// overwriting it (K-panels after the first).
struct Tune {
  int pf = 0, pf_t = 2, pk = 4;
  bool nt = false, accum = false;
};

#define GESPMM_DECLARE_FLAVOUR(NS)                                                                       \
  namespace NS {                                                                                         \
  void serial(const Csr& A, const float* B, float* C, int N, const Tune& tn);                            \
  void omp_rows(const Csr& A, const float* B, float* C, int N, double* busy, const Tune& tn);            \
  void omp_rows(const Csr& A, const uint16_t* B, float* C, int N, double* busy, const Tune& tn);         \
  void blocked(const Csr& A, const float* B, float* C, int N, int NB, double* busy, const Tune& tn);     \
  void omp_merge(const Csr& A, const float* B, float* C, int N, double* busy, int k, const Tune& tn);    \
  void omp_merge(const Csr& A, const uint16_t* B, float* C, int N, double* busy, int k, const Tune& tn); \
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
// +pf<D>[t0|t1|t2]: prefetch the B row of the nonzero D ahead (B2a); not allowed on serial / mkl. The optional tN picks
//   the target cache level (O3): t2 = prefetcht2, the original behaviour (default, not printed); t1 = prefetcht1;
//   t0 = prefetcht0. Only the first cache line of the B row (at the tile's column) is touched.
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
// Optimisation suffixes (docs/review/CPU_O_SPEC.md), on omp:* and merge[:k] (blk: +pf only), any order, each once;
// labels print them in the order +pf, +pk, +nt, +kp, +bf16:
//   +nt | +ntauto[<MiB>] | +nt0   O1: non-temporal (streaming) stores for C. +nt always; +ntauto (the default on omp:*
//                          and merge since D-206, so the plain label means it) only when M * N * 4 bytes
//                          exceeds <MiB> MiB (default 32, one CCD's L3; printed when not 32). Needs AVX-512 and a
//                          64-byte aligned C tile, else normal stores; the avx2 / scalar flavours ignore it.
//   +kp<P> | +kpauto[<MiB>]  O4: L3 K-panel tiling, omp:* only. A is split into column panels of P columns (kpauto:
//                          P = (MiB / 2) MiB / (4 * N), MiB default 32); panels are built by opt_prepare (preprocessing),
//                          then every row is processed over panel 0 (writes C), panel 1 (adds into C), ... One panel
//                          (P >= K) runs the base kernel. Cannot combine with +nt.
//   +bf16                  O6: B stored as bf16 (converted once by opt_prepare), fp32 accumulation, fp32 C; omp:* and merge.
// simd = 512 (AVX-512, default) | 256 (AVX2) | 0 (scalar, vectorisation disabled)
struct CpuConfig {
  Algo algo = Algo::OmpRows;
  std::string sched = "static";
  int chunk = 0;
  int nb = 0;
  int simd = 512;
  int pf = 0;  // prefetch distance in nonzeros, 0 = off
  int pf_t = 2;  // prefetch target: 2 = prefetcht2 (original), 1 = prefetcht1, 0 = prefetcht0
  int nt = 2, nt_mib = 32;  // O1: 0 = off (+nt0), 1 = +nt, 2 = +ntauto (threshold nt_mib MiB on M * N * 4 bytes);
                            // 2 is the default on omp:* / merge since D-206, 0 on every other algorithm
  int kp = 0;               // O4: A columns per panel, 0 = off
  bool kp_auto = false;     // O4: +kpauto, P from kp_l3_mib
  int kp_l3_mib = 32;
  bool bf16 = false;        // O6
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

// O4 / O6 preprocessing, timed (like mkl_prepare): +kp panel CSRs and the +bf16 copy of B. Must be called, with the same (A, N,
// c), before run_config for any config with c.kp / c.kp_auto / c.bf16 (run_config throws otherwise); a no-op returning true for
// other configs. Returns false when the panels would need too much memory. Release with opt_release().
bool opt_prepare(const Csr& A, const float* B, int N, const CpuConfig& c, double* preprocess_ms);
void opt_release();
size_t opt_panel_count();                       // panels built by the last opt_prepare (0 = single panel / base path)
int kp_panel_cols(const CpuConfig& c, int N);  // P for this config (0 when not panelled)

// bf16 helpers (round to nearest even; B is finite): the value the +bf16 kernels see for a float.
inline uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
inline float bf16_to_f32(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}
inline std::vector<float> bf16_rounded(const float* B, size_t n) {
  std::vector<float> r(n);
  for (size_t i = 0; i < n; ++i) r[i] = bf16_to_f32(f32_to_bf16(B[i]));
  return r;
}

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
