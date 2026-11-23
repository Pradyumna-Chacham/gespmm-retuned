// Our implementation of GE-SpMM (Huang et al., SC'20), written from the paper's Algorithms 1-3,
// plus the knobs this project tunes.
//
//   C[M x N] = A[M x K] (CSR) * B[K x N], all row-major, fp32.
//
// Mapping (same as the paper): one warp per sparse row, blockDim = (32, RPB), so a block holds
// RPB rows. Lane `l` owns VEC consecutive output columns at base + (l + 32*c)*VEC for c < CF,
// so one block column covers 32*CF*VEC outputs.
//
//   naive  (Algorithm 1): every lane reads colind/val[p] itself (broadcast-like loads).
//          CF > 1 gives "CWM without CRC", an ablation point. VEC = 1 only.
//   crc    (Algorithms 2+3): the warp loads 32 nonzeros of its row at once (coalesced) into a
//          per-warp shared-memory tile, then all lanes walk the tile. CF > 1 adds CWM.
//
// Knobs beyond the paper:
//   RPB      rows per block (paper: 8)
//   VEC      1/2/4: float/float2/float4 loads of B and stores of C (Sputnik-style). Needs N % VEC == 0.
//   LDG      true: read-only data path (__ldg, ld.global.nc); false: normal cached loads (__ldca).
//            Both are explicit so the compiler can't silently pick one for us.
//   swizzle  optional row permutation (rows sorted by length, longest first), see RowPerm below.
//
// Differences from the original code (legacy_kernels.cuh), none of which change the algorithm:
// templates instead of copy-pasted kernels; 64-bit B/C offsets (the original overflows once
// max(M,K) * N > 2^31); raw column indices in the tile; static shared memory; an unchecked fast
// path for full column blocks.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <type_traits>
#include <string>
#include <vector>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gespmm {

struct KernelConfig {
  bool crc = true;
  int cf = 2;    // 1, 2, 4, 8
  int rpb = 8;   // 1, 2, 4, 8, 16
  int vec = 1;   // 1, 2, 4
  bool ldg = true;
  bool swizzle = false;
  bool split = false;  // rows longer than kSplitChunk nonzeros are cut across warps (launch_split)
  int sub = 32;        // lanes per row: 32, or 16 / 8 to pack 2 / 4 rows into a warp at small N (I-13)
  bool half = false;   // B and C in fp16, accumulation in fp32 (I-18; launch_gespmm_h)
  bool max = false;    // max aggregation instead of sum (I-16; fp32, no split / sub-warp)
  int tile = 32;       // nonzeros staged per round: 32, or 64 (I-17; fp32 sum, full warps)
  int merge = 0;       // merge path (D-159): rows + nonzeros per warp segment; 0 = row split (gpu/merge_spmm.cuh)
  bool matomic = false;  // merge only: atomicAdd ablation (non-deterministic; CF 1/2, RPB 2/4), label _mpa
  bool mfix = false;     // merge only: two-kernel deterministic fix-up (merge_fixup_runs), label _mpf; excludes matomic
  bool bins = false;     // row binning by length (A1, BinPlan): sub-warps for short rows at N <= 32; sub must be 32, label _bin1
  int pipe = 0;  // O2: bit 0 = prefetch the next tile's colind/val, bit 1 = batched B loads; 0 = off
  bool bf16 = false;  // O5: B and C in bf16, accumulation in fp32; excludes half (launch_gespmm_lp<__nv_bfloat16>)

  // Columns covered by one block column.
  int cols_per_block() const { return sub * cf * vec; }
  int rows_per_block() const { return crc ? rpb * (32 / sub) : rpb; }

  std::string name() const {
    if (!crc) return "naive_cf" + std::to_string(cf) + "_rpb" + std::to_string(rpb);
    return "crc_cf" + std::to_string(cf) + "_rpb" + std::to_string(rpb) + "_v" + std::to_string(vec) +
           "_ldg" + std::to_string(int(ldg)) + "_sw" + std::to_string(int(swizzle)) + (split ? "_sp1" : "") + (bins ? "_bin1" : "") +
           (sub != 32 ? "_sub" + std::to_string(sub) : "") + (half ? "_f16" : "") + (bf16 ? "_bf16" : "") + (max ? "_max" : "") + (tile != 32 ? "_t" + std::to_string(tile) : "") +
           (merge ? (matomic ? "_mpa" : mfix ? "_mpf" : "_mp") + std::to_string(merge) : "") +
           (pipe != 0 ? "_pp" + std::to_string(pipe) : "");
  }
};

namespace kernels {

// ---------------------------------------------------------------- explicit load flavours
template <bool LDG, typename T>
__device__ __forceinline__ T load(const T* p) {
  if constexpr (LDG) return __ldg(p);
  else return __ldca(p);
}

template <int VEC> struct VecT;
template <> struct VecT<1> { using type = float; };
template <> struct VecT<2> { using type = float2; };
template <> struct VecT<4> { using type = float4; };

__device__ __forceinline__ void fma_vec(float* acc, float a, float b) { acc[0] += a * b; }
__device__ __forceinline__ void fma_vec(float* acc, float a, float2 b) { acc[0] += a * b.x; acc[1] += a * b.y; }
__device__ __forceinline__ void fma_vec(float* acc, float a, float4 b) {
  acc[0] += a * b.x; acc[1] += a * b.y; acc[2] += a * b.z; acc[3] += a * b.w;
}
__device__ __forceinline__ void store_vec(float* p, const float* acc, float*) { *p = acc[0]; }
__device__ __forceinline__ void store_vec(float* p, const float* acc, float2*) {
  *reinterpret_cast<float2*>(p) = make_float2(acc[0], acc[1]);
}
__device__ __forceinline__ void store_vec(float* p, const float* acc, float4*) {
  *reinterpret_cast<float4*>(p) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// Max aggregation (I-16): acc = max(acc, a * b) instead of acc += a * b (fp32 only).
__device__ __forceinline__ void max_vec(float* acc, float a, float b) { acc[0] = fmaxf(acc[0], a * b); }
__device__ __forceinline__ void max_vec(float* acc, float a, float2 b) {
  acc[0] = fmaxf(acc[0], a * b.x); acc[1] = fmaxf(acc[1], a * b.y);
}
__device__ __forceinline__ void max_vec(float* acc, float a, float4 b) {
  acc[0] = fmaxf(acc[0], a * b.x); acc[1] = fmaxf(acc[1], a * b.y);
  acc[2] = fmaxf(acc[2], a * b.z); acc[3] = fmaxf(acc[3], a * b.w);
}

// Half-precision features (I-18): B and C in fp16, A's values and the accumulation in fp32.
struct alignas(8) Half4 {
  __half2 lo, hi;
};
template <typename T, int VEC> struct VecTT { using type = typename VecT<VEC>::type; };  // float
template <> struct VecTT<__half, 1> { using type = __half; };
template <> struct VecTT<__half, 2> { using type = __half2; };
template <> struct VecTT<__half, 4> { using type = Half4; };

template <bool LDG>
__device__ __forceinline__ Half4 load(const Half4* p) {  // 8-byte load, then reinterpret
  const uint2 u = LDG ? __ldg(reinterpret_cast<const uint2*>(p)) : __ldca(reinterpret_cast<const uint2*>(p));
  Half4 h;
  memcpy(&h, &u, sizeof h);
  return h;
}
__device__ __forceinline__ void fma_vec(float* acc, float a, __half b) { acc[0] += a * __half2float(b); }
__device__ __forceinline__ void fma_vec(float* acc, float a, __half2 b) {
  const float2 f = __half22float2(b);
  acc[0] += a * f.x; acc[1] += a * f.y;
}
__device__ __forceinline__ void fma_vec(float* acc, float a, Half4 b) {
  fma_vec(acc, a, b.lo);
  fma_vec(acc + 2, a, b.hi);
}
__device__ __forceinline__ void store_vec(__half* p, const float* acc, __half*) { *p = __float2half_rn(acc[0]); }
__device__ __forceinline__ void store_vec(__half* p, const float* acc, __half2*) {
  *reinterpret_cast<__half2*>(p) = __floats2half2_rn(acc[0], acc[1]);
}
__device__ __forceinline__ void store_vec(__half* p, const float* acc, Half4*) {
  *reinterpret_cast<Half4*>(p) = Half4{__floats2half2_rn(acc[0], acc[1]), __floats2half2_rn(acc[2], acc[3])};
}

// bf16 features (O5): same layout as the fp16 block. Only conversions that cuda_bf16.h provides below sm_80
// (no bf16 arithmetic); the cache-operator loads go through the raw 16 / 32 / 64-bit integer types.
struct alignas(8) Bf164 {
  __nv_bfloat162 lo, hi;
};
template <> struct VecTT<__nv_bfloat16, 1> { using type = __nv_bfloat16; };
template <> struct VecTT<__nv_bfloat16, 2> { using type = __nv_bfloat162; };
template <> struct VecTT<__nv_bfloat16, 4> { using type = Bf164; };

template <bool LDG>
__device__ __forceinline__ __nv_bfloat16 load(const __nv_bfloat16* p) {
  const unsigned short u = LDG ? __ldg(reinterpret_cast<const unsigned short*>(p)) : __ldca(reinterpret_cast<const unsigned short*>(p));
  __nv_bfloat16 h;
  memcpy(&h, &u, sizeof h);
  return h;
}
template <bool LDG>
__device__ __forceinline__ __nv_bfloat162 load(const __nv_bfloat162* p) {
  const unsigned u = LDG ? __ldg(reinterpret_cast<const unsigned*>(p)) : __ldca(reinterpret_cast<const unsigned*>(p));
  __nv_bfloat162 h;
  memcpy(&h, &u, sizeof h);
  return h;
}
template <bool LDG>
__device__ __forceinline__ Bf164 load(const Bf164* p) {  // 8-byte load, then reinterpret
  const uint2 u = LDG ? __ldg(reinterpret_cast<const uint2*>(p)) : __ldca(reinterpret_cast<const uint2*>(p));
  Bf164 h;
  memcpy(&h, &u, sizeof h);
  return h;
}
__device__ __forceinline__ void fma_vec(float* acc, float a, __nv_bfloat16 b) { acc[0] += a * __bfloat162float(b); }
__device__ __forceinline__ void fma_vec(float* acc, float a, __nv_bfloat162 b) {
  const float2 f = __bfloat1622float2(b);
  acc[0] += a * f.x; acc[1] += a * f.y;
}
__device__ __forceinline__ void fma_vec(float* acc, float a, Bf164 b) {
  fma_vec(acc, a, b.lo);
  fma_vec(acc + 2, a, b.hi);
}
__device__ __forceinline__ void store_vec(__nv_bfloat16* p, const float* acc, __nv_bfloat16*) { *p = __float2bfloat16_rn(acc[0]); }
__device__ __forceinline__ void store_vec(__nv_bfloat16* p, const float* acc, __nv_bfloat162*) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(acc[0], acc[1]);
}
__device__ __forceinline__ void store_vec(__nv_bfloat16* p, const float* acc, Bf164*) {
  *reinterpret_cast<Bf164*>(p) = Bf164{__floats2bfloat162_rn(acc[0], acc[1]), __floats2bfloat162_rn(acc[2], acc[3])};
}

// ---------------------------------------------------------------- Algorithm 1
template <int CF>
__global__ void naive(int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
                      const float* __restrict__ val, const float* __restrict__ B, float* __restrict__ C) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= M) return;
  const int col0 = blockIdx.y * (32 * CF) + threadIdx.x;
  float acc[CF];
#pragma unroll
  for (int c = 0; c < CF; ++c) acc[c] = 0.0f;

  const int lo = rowptr[row], hi = rowptr[row + 1];
  for (int p = lo; p < hi; ++p) {
    const float a = val[p];
    const float* b = B + size_t(colind[p]) * N;
#pragma unroll
    for (int c = 0; c < CF; ++c) {
      const int j = col0 + 32 * c;
      if (j < N) acc[c] += a * b[j];
    }
  }
  float* out = C + size_t(row) * N;
#pragma unroll
  for (int c = 0; c < CF; ++c) {
    const int j = col0 + 32 * c;
    if (j < N) out[j] = acc[c];
  }
}

// ---------------------------------------------------------------- warp tracing (I-10)
// One record per warp of column block 0, written only by the TRACE instantiations of crc (bench_gpu
// --trace). Production kernels are TRACE = false, so this compiles out of them entirely.
struct TraceRec {
  unsigned long long t0, t1;  // %globaltimer (ns) when the warp started / finished its row
  int row, len, sm, pad;
};
__device__ TraceRec* g_trace = nullptr;

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int sm_id() {
  int s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

// ---------------------------------------------------------------- Algorithms 2 + 3 (+ knobs)
// SUB = lanes per row (I-13, sub-warp mapping). 32 is GE-SpMM's one row per warp; 16 or 8 put 32/SUB
// rows in one warp for small N, where a full warp would leave lanes idle. Every SUB-dependent
// expression below reduces to the original code at SUB = 32.
// T = element type of B and C: float, or __half for fp16 features (I-18; accumulation stays fp32).
// MAX: the reduction is max instead of sum (I-16); an empty row gives 0 (PyTorch Geometric's convention).
// TILE: nonzeros staged per row per round (I-17): 32 (one per lane, GE-SpMM) or 64 (two per lane:
// half the warp syncs on long rows, twice the shared memory). Full warps only.
template <int CF, int RPB, int VEC, bool LDG, bool TRACE = false, int SUB = 32, typename T = float, bool MAX = false,
          int TILE = 32, int PIPE = 0>
__global__ void __launch_bounds__(32 * RPB)
crc(int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
    const float* __restrict__ val, const T* __restrict__ B, T* __restrict__ C,
    const int* __restrict__ perm) {
  static_assert(SUB == 32 || SUB == 16 || SUB == 8, "SUB must be 32, 16 or 8");
  static_assert(TILE == 32 || (TILE == 64 && SUB == 32), "TILE 64 needs full warps");
  static_assert(PIPE >= 0 && PIPE <= 3, "PIPE must be 0..3");
  static_assert(PIPE == 0 || (TILE == 32 && SUB == 32 && !MAX && !TRACE), "PIPE needs the plain full-warp tile-32 sum kernel");
  constexpr int kPerRow = TILE == 32 ? SUB : TILE;  // tile slots per row
  using V = typename VecTT<T, VEC>::type;
  __shared__ int tile_col[RPB * (TILE == 32 ? 32 : TILE)];
  __shared__ float tile_val[RPB * (TILE == 32 ? 32 : TILE)];

  constexpr int kRowsPerWarp = 32 / SUB;
  const int lane = threadIdx.x % SUB, sub = threadIdx.x / SUB, warp = threadIdx.y;
  const unsigned mask = unsigned(((1ull << SUB) - 1ull) << (sub * SUB));  // this row's lanes (all 32 at SUB = 32)
  const int slot = (blockIdx.x * RPB + warp) * kRowsPerWarp + sub;
  if (slot >= M) return;  // a row's lanes leave together; only sync over `mask` is used below
  unsigned long long t_start = 0;
  if constexpr (TRACE) t_start = global_ns();
  const int row = perm ? perm[slot] : slot;
  int* tcol = tile_col + warp * (TILE == 32 ? 32 : TILE) + sub * kPerRow;
  float* tval = tile_val + warp * (TILE == 32 ? 32 : TILE) + sub * kPerRow;

  constexpr int kColsPerBlock = SUB * CF * VEC;
  const int col0 = blockIdx.y * kColsPerBlock + lane * VEC;  // first column of this lane's c=0 vector
  // All block columns except possibly the last are fully inside N: no bounds checks there.
  const bool full = (blockIdx.y + 1) * kColsPerBlock <= N;

  float acc[CF * VEC];
#pragma unroll
  for (int i = 0; i < CF * VEC; ++i) acc[i] = MAX ? -INFINITY : 0.0f;

  const int lo = load<LDG>(rowptr + row), hi = load<LDG>(rowptr + row + 1);
  // O2 batch size: B vector loads issued per step (PIPE bit 1).
  [[maybe_unused]] constexpr int kBatch = (32 / (CF * VEC)) < 2 ? 2 : (32 / (CF * VEC)) > 8 ? 8 : 32 / (CF * VEC);
  // O2 bit 0: the next tile's colind / val, held in registers while Phase 2 runs.
  [[maybe_unused]] int ncol[(PIPE & 1) ? kPerRow / SUB : 1];
  [[maybe_unused]] float nval[(PIPE & 1) ? kPerRow / SUB : 1];
  if constexpr (PIPE & 1) {
#pragma unroll
    for (int q = 0; q < kPerRow / SUB; ++q) {
      const int p = lo + q * SUB + lane;
      ncol[q] = 0;
      nval[q] = 0.0f;
      if (p < hi) {
        ncol[q] = load<LDG>(colind + p);
        nval[q] = load<LDG>(val + p);
      }
    }
  }
  for (int base = lo; base < hi; base += kPerRow) {
    if constexpr (PIPE & 1) {
      // Phase 1 (prefetched): store this tile from registers, then start the next tile's loads.
#pragma unroll
      for (int q = 0; q < kPerRow / SUB; ++q) {
        if (base + q * SUB + lane < hi) {
          tcol[q * SUB + lane] = ncol[q];
          tval[q * SUB + lane] = nval[q];
        }
      }
      __syncwarp(mask);
#pragma unroll
      for (int q = 0; q < kPerRow / SUB; ++q) {
        const int p = base + kPerRow + q * SUB + lane;
        if (p < hi) {
          ncol[q] = load<LDG>(colind + p);
          nval[q] = load<LDG>(val + p);
        }
      }
    } else {
    // Phase 1: coalesced load of up to kPerRow nonzeros (one or two per lane).
#pragma unroll
    for (int q = 0; q < kPerRow / SUB; ++q) {
      const int p = base + q * SUB + lane;
      if (p < hi) {
        tcol[q * SUB + lane] = load<LDG>(colind + p);
        tval[q * SUB + lane] = load<LDG>(val + p);
      }
    }
    __syncwarp(mask);
    }
    // Phase 2: every lane walks the tile; each nonzero feeds CF*VEC output columns.
    const int count = min(kPerRow, hi - base);
    if constexpr (PIPE & 2) {
      for (int kk = 0; kk < count; kk += kBatch) {
        float av[kBatch];
        V bq[kBatch][CF];
#pragma unroll
        for (int u = 0; u < kBatch; ++u) {
          av[u] = 0.0f;
          if (kk + u < count) {
            av[u] = tval[kk + u];
            const T* b = B + size_t(tcol[kk + u]) * N + col0;
#pragma unroll
            for (int c = 0; c < CF; ++c)
              if (full || col0 + SUB * VEC * c < N) bq[u][c] = load<LDG>(reinterpret_cast<const V*>(b + SUB * VEC * c));
          }
        }
#pragma unroll
        for (int u = 0; u < kBatch; ++u) {
          if (kk + u < count) {
#pragma unroll
            for (int c = 0; c < CF; ++c)
              if (full || col0 + SUB * VEC * c < N) fma_vec(acc + c * VEC, av[u], bq[u][c]);
          }
        }
      }
    } else
    for (int kk = 0; kk < count; ++kk) {
      const float a = tval[kk];
      const T* b = B + size_t(tcol[kk]) * N + col0;
#pragma unroll
      for (int c = 0; c < CF; ++c) {
        // With N % VEC == 0 and col a multiple of VEC, col < N implies the whole vector is in range.
        if (full || col0 + SUB * VEC * c < N)
        {
          if constexpr (MAX) max_vec(acc + c * VEC, a, load<LDG>(reinterpret_cast<const V*>(b + SUB * VEC * c)));
          else fma_vec(acc + c * VEC, a, load<LDG>(reinterpret_cast<const V*>(b + SUB * VEC * c)));
        }
      }
    }
    __syncwarp(mask);  // the tile is overwritten by the next iteration
  }

  if constexpr (MAX) {
    if (hi == lo) {
#pragma unroll
      for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
    }
  }
  T* out = C + size_t(row) * N + col0;
#pragma unroll
  for (int c = 0; c < CF; ++c)
    if (full || col0 + SUB * VEC * c < N) store_vec(out + SUB * VEC * c, acc + c * VEC, static_cast<V*>(nullptr));
  if constexpr (TRACE) {
    __syncwarp(mask);
    if (lane == 0 && blockIdx.y == 0 && g_trace) g_trace[slot] = TraceRec{t_start, global_ns(), row, hi - lo, sm_id(), 0};
  }
}

// Long-row split (I-20): sums the per-chunk partial rows of each long row, in chunk order, so the
// result is the same on every run (no atomics).
__global__ void reduce_chunks(int n_long, int N, const int* __restrict__ long_rows, const int* __restrict__ chunk_off,
                              const float* __restrict__ partial, float* __restrict__ C) {
  const int j = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= N) return;
  float s = 0.0f;
  for (int k = chunk_off[j]; k < chunk_off[j + 1]; ++k) s += partial[size_t(k) * N + col];
  C[size_t(long_rows[j]) * N + col] = s;
}

// Backward of max aggregation (I-16): dB[k, j] += a_ik * dC[i, j] for the edge (i, k) that produced
// C[i, j]. The forward keeps no argmax; this kernel recovers it by walking the row again and taking
// the first nonzero whose product equals C[i, j] bit for bit (the forward computes the same float
// product and fmaxf returns one of its inputs, so exactly one match is the one it kept, or the first
// of several equal ones). Empty rows (C = 0 by convention) get no gradient. One warp covers one row
// and 32 consecutive columns, so reads of B, C and dC are coalesced. dB must be zeroed first; the
// scatter uses atomicAdd, so the order of the additions into one dB element varies between runs.
__global__ void max_backward(int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
                             const float* __restrict__ val, const float* __restrict__ B, const float* __restrict__ C,
                             const float* __restrict__ dC, float* __restrict__ dB) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  const int j = blockIdx.y * 32 + threadIdx.x;
  if (row >= M || j >= N) return;
  const float target = C[size_t(row) * N + j];
  const int lo = rowptr[row], hi = rowptr[row + 1];
  for (int p = lo; p < hi; ++p) {
    const float a = val[p];
    const int k = colind[p];
    if (a * B[size_t(k) * N + j] == target) {
      atomicAdd(dB + size_t(k) * N + j, a * dC[size_t(row) * N + j]);
      return;
    }
  }
}

__global__ void row_lengths(int M, const int* __restrict__ rowptr, int* __restrict__ len, int* __restrict__ ids) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < M) {
    len[i] = rowptr[i + 1] - rowptr[i];
    ids[i] = i;
  }
}

// ---------------------------------------------------------------- template dispatch
using CrcFn = void (*)(int, int, const int*, const int*, const float*, const float*, float*, const int*);

template <int CF, int RPB, int VEC>
CrcFn pick_ldg(bool ldg) { return ldg ? &crc<CF, RPB, VEC, true> : &crc<CF, RPB, VEC, false>; }

// Traced instantiations (LDG on only), referenced only by bench_gpu --trace.
template <int CF, int RPB>
CrcFn pick_traced_vec(int vec) {
  switch (vec) {
    case 1: return &crc<CF, RPB, 1, true, true>;
    case 2: return &crc<CF, RPB, 2, true, true>;
    case 4: return &crc<CF, RPB, 4, true, true>;
  }
  return nullptr;
}
template <int CF>
CrcFn pick_traced_rpb(int rpb, int vec) {
  switch (rpb) {
    case 1: return pick_traced_vec<CF, 1>(vec);
    case 2: return pick_traced_vec<CF, 2>(vec);
    case 4: return pick_traced_vec<CF, 4>(vec);
    case 8: return pick_traced_vec<CF, 8>(vec);
    case 16: return pick_traced_vec<CF, 16>(vec);
  }
  return nullptr;
}
inline CrcFn pick_crc_traced(int cf, int rpb, int vec) {
  switch (cf) {
    case 1: return pick_traced_rpb<1>(rpb, vec);
    case 2: return pick_traced_rpb<2>(rpb, vec);
    case 4: return pick_traced_rpb<4>(rpb, vec);
    case 8: return pick_traced_rpb<8>(rpb, vec);
  }
  return nullptr;
}

template <int CF, int RPB>
CrcFn pick_vec(int vec, bool ldg) {
  switch (vec) {
    case 1: return pick_ldg<CF, RPB, 1>(ldg);
    case 2: return pick_ldg<CF, RPB, 2>(ldg);
    case 4: return pick_ldg<CF, RPB, 4>(ldg);
  }
  return nullptr;
}

template <int CF>
CrcFn pick_rpb(int rpb, int vec, bool ldg) {
  switch (rpb) {
    case 1: return pick_vec<CF, 1>(vec, ldg);
    case 2: return pick_vec<CF, 2>(vec, ldg);
    case 4: return pick_vec<CF, 4>(vec, ldg);
    case 8: return pick_vec<CF, 8>(vec, ldg);
    case 16: return pick_vec<CF, 16>(vec, ldg);
  }
  return nullptr;
}

// Sub-warp instantiations (I-13): LDG on, CF and VEC 1 or 2 (enough to fill N <= 32).
template <int SUB, int CF, int VEC>
CrcFn pick_sub_rpb(int rpb) {
  switch (rpb) {
    case 1: return &crc<CF, 1, VEC, true, false, SUB>;
    case 2: return &crc<CF, 2, VEC, true, false, SUB>;
    case 4: return &crc<CF, 4, VEC, true, false, SUB>;
    case 8: return &crc<CF, 8, VEC, true, false, SUB>;
    case 16: return &crc<CF, 16, VEC, true, false, SUB>;
  }
  return nullptr;
}
template <int SUB>
CrcFn pick_sub(int cf, int rpb, int vec) {
  if (cf == 1 && vec == 1) return pick_sub_rpb<SUB, 1, 1>(rpb);
  if (cf == 2 && vec == 1) return pick_sub_rpb<SUB, 2, 1>(rpb);
  if (cf == 1 && vec == 2) return pick_sub_rpb<SUB, 1, 2>(rpb);
  if (cf == 2 && vec == 2) return pick_sub_rpb<SUB, 2, 2>(rpb);
  return nullptr;
}

inline CrcFn pick_crc(int cf, int rpb, int vec, bool ldg, int sub = 32) {
  if (sub != 32) {
    if (!ldg) return nullptr;
    if (sub == 16) return pick_sub<16>(cf, rpb, vec);
    if (sub == 8) return pick_sub<8>(cf, rpb, vec);
    return nullptr;
  }
  switch (cf) {
    case 1: return pick_rpb<1>(rpb, vec, ldg);
    case 2: return pick_rpb<2>(rpb, vec, ldg);
    case 4: return pick_rpb<4>(rpb, vec, ldg);
    case 8: return pick_rpb<8>(rpb, vec, ldg);
  }
  return nullptr;
}

// 64-wide tile instantiations (I-17): fp32, LDG on, full warps, CF 1-2, RPB 4 or 8, every VEC.
template <int CF, int RPB>
CrcFn pick_t64_vec(int vec) {
  switch (vec) {
    case 1: return &crc<CF, RPB, 1, true, false, 32, float, false, 64>;
    case 2: return &crc<CF, RPB, 2, true, false, 32, float, false, 64>;
    case 4: return &crc<CF, RPB, 4, true, false, 32, float, false, 64>;
  }
  return nullptr;
}
inline CrcFn pick_crc_t64(int cf, int rpb, int vec, bool ldg, int sub) {
  if (!ldg || sub != 32) return nullptr;
  if (cf == 1 && rpb == 4) return pick_t64_vec<1, 4>(vec);
  if (cf == 1 && rpb == 8) return pick_t64_vec<1, 8>(vec);
  if (cf == 2 && rpb == 4) return pick_t64_vec<2, 4>(vec);
  if (cf == 2 && rpb == 8) return pick_t64_vec<2, 8>(vec);
  return nullptr;
}

// O2 software-pipelined instantiations: fp32 sum, LDG on, full warps, tile 32, CF 1/2/4, RPB 1/2/4/8, VEC 1/2/4,
// PIPE 1/2/3 (108 kernels). Everything else returns nullptr.
template <int CF, int RPB, int VEC>
CrcFn pick_pipe_p(int pipe) {
  switch (pipe) {
    case 1: return &crc<CF, RPB, VEC, true, false, 32, float, false, 32, 1>;
    case 2: return &crc<CF, RPB, VEC, true, false, 32, float, false, 32, 2>;
    case 3: return &crc<CF, RPB, VEC, true, false, 32, float, false, 32, 3>;
  }
  return nullptr;
}
template <int CF, int RPB>
CrcFn pick_pipe_vec(int vec, int pipe) {
  switch (vec) {
    case 1: return pick_pipe_p<CF, RPB, 1>(pipe);
    case 2: return pick_pipe_p<CF, RPB, 2>(pipe);
    case 4: return pick_pipe_p<CF, RPB, 4>(pipe);
  }
  return nullptr;
}
template <int CF>
CrcFn pick_pipe_rpb(int rpb, int vec, int pipe) {
  switch (rpb) {
    case 1: return pick_pipe_vec<CF, 1>(vec, pipe);
    case 2: return pick_pipe_vec<CF, 2>(vec, pipe);
    case 4: return pick_pipe_vec<CF, 4>(vec, pipe);
    case 8: return pick_pipe_vec<CF, 8>(vec, pipe);
  }
  return nullptr;
}
inline CrcFn pick_crc_pipe(int cf, int rpb, int vec, int pipe) {
  switch (cf) {
    case 1: return pick_pipe_rpb<1>(rpb, vec, pipe);
    case 2: return pick_pipe_rpb<2>(rpb, vec, pipe);
    case 4: return pick_pipe_rpb<4>(rpb, vec, pipe);
  }
  return nullptr;
}

// max-aggregation instantiations (I-16): fp32, LDG on, full warps, CF 1-4, every RPB and VEC.
template <int CF, int RPB>
CrcFn pick_max_vec(int vec) {
  switch (vec) {
    case 1: return &crc<CF, RPB, 1, true, false, 32, float, true>;
    case 2: return &crc<CF, RPB, 2, true, false, 32, float, true>;
    case 4: return &crc<CF, RPB, 4, true, false, 32, float, true>;
  }
  return nullptr;
}
template <int CF>
CrcFn pick_max_rpb(int rpb, int vec) {
  switch (rpb) {
    case 1: return pick_max_vec<CF, 1>(vec);
    case 2: return pick_max_vec<CF, 2>(vec);
    case 4: return pick_max_vec<CF, 4>(vec);
    case 8: return pick_max_vec<CF, 8>(vec);
    case 16: return pick_max_vec<CF, 16>(vec);
  }
  return nullptr;
}
inline CrcFn pick_crc_max(int cf, int rpb, int vec, bool ldg, int sub) {
  if (!ldg || sub != 32) return nullptr;
  switch (cf) {
    case 1: return pick_max_rpb<1>(rpb, vec);
    case 2: return pick_max_rpb<2>(rpb, vec);
    case 4: return pick_max_rpb<4>(rpb, vec);
  }
  return nullptr;
}

// Low-precision instantiations (I-18 fp16, O5 bf16; T = __half or __nv_bfloat16): LDG on, full warps, CF 1-4,
// every RPB and VEC. One code path for both types.
template <typename T>
using CrcFnT = void (*)(int, int, const int*, const int*, const float*, const T*, T*, const int*);
using CrcFnH = CrcFnT<__half>;
template <typename T, int CF, int RPB>
CrcFnT<T> pick_lp_vec(int vec) {
  switch (vec) {
    case 1: return &crc<CF, RPB, 1, true, false, 32, T>;
    case 2: return &crc<CF, RPB, 2, true, false, 32, T>;
    case 4: return &crc<CF, RPB, 4, true, false, 32, T>;
  }
  return nullptr;
}
template <typename T, int CF>
CrcFnT<T> pick_lp_rpb(int rpb, int vec) {
  switch (rpb) {
    case 1: return pick_lp_vec<T, CF, 1>(vec);
    case 2: return pick_lp_vec<T, CF, 2>(vec);
    case 4: return pick_lp_vec<T, CF, 4>(vec);
    case 8: return pick_lp_vec<T, CF, 8>(vec);
    case 16: return pick_lp_vec<T, CF, 16>(vec);
  }
  return nullptr;
}
template <typename T>
CrcFnT<T> pick_crc_lp(int cf, int rpb, int vec, bool ldg, int sub) {
  if (!ldg || sub != 32) return nullptr;
  switch (cf) {
    case 1: return pick_lp_rpb<T, 1>(rpb, vec);
    case 2: return pick_lp_rpb<T, 2>(rpb, vec);
    case 4: return pick_lp_rpb<T, 4>(rpb, vec);
  }
  return nullptr;
}
inline CrcFnH pick_crc_h(int cf, int rpb, int vec, bool ldg, int sub) { return pick_crc_lp<__half>(cf, rpb, vec, ldg, sub); }

using NaiveFn = void (*)(int, int, const int*, const int*, const float*, const float*, float*);
inline NaiveFn pick_naive(int cf) {
  switch (cf) {
    case 1: return &naive<1>;
    case 2: return &naive<2>;
    case 4: return &naive<4>;
    case 8: return &naive<8>;
  }
  return nullptr;
}

}  // namespace kernels

// Config for a binned sub-warp launch (A1): cfg's RPB / LDG with `sub` lanes per row, and CF / VEC chosen
// from N alone so one block column covers N where it can (D-169: inheriting the full-warp CF 1 / VEC 1
// left 8-lane rows covering 8 of 16-32 columns). VEC 2 if it divides N and sub*2 <= N, then
// CF = clamp(N / (sub*VEC), 1, 2); both stay in {1, 2}, which pick_crc has for sub 8 / 16.
inline KernelConfig bin_sub_config(KernelConfig c, int sub, int N) {
  c.bins = false;
  c.sub = sub;
  c.vec = (N % 2 == 0 && sub * 2 <= N) ? 2 : 1;
  c.cf = std::max(1, std::min(2, N / (sub * c.vec)));
  return c;
}

// Is this configuration valid for this N? (VEC must divide N; naive has no VEC/LDG/swizzle.)
inline bool config_valid(const KernelConfig& c, int N) {
  if (c.half && c.bf16) return false;  // one low-precision type at a time
  const bool lowp = c.half || c.bf16;
  if (!c.crc)
    return kernels::pick_naive(c.cf) && c.rpb >= 1 && c.rpb <= 32 && c.vec == 1 && !c.swizzle && c.sub == 32 && !lowp &&
           !c.max && c.pipe == 0;
  if (c.pipe != 0) {  // O2: only the instantiated pipe kernels (kernels::pick_crc_pipe / pick_merge_pipe)
    if (c.pipe < 1 || c.pipe > 3) return false;
    if (c.sub != 32 || c.tile != 32 || !c.ldg || lowp || c.max || c.split || c.bins) return false;
    if (!(c.cf == 1 || c.cf == 2 || c.cf == 4) || !(c.rpb == 1 || c.rpb == 2 || c.rpb == 4 || c.rpb == 8)) return false;
    if (!(c.vec == 1 || c.vec == 2 || c.vec == 4) || N % c.vec != 0) return false;
    if (c.merge) return c.merge >= 1 && !c.matomic && !c.mfix && !c.swizzle;
    return !c.matomic && !c.mfix;
  }
  if (c.matomic && !c.merge) return false;
  if (c.mfix && !c.merge) return false;
  if (c.matomic && c.mfix) return false;
  if ((c.matomic || c.mfix) && !((c.cf == 1 || c.cf == 2) && (c.rpb == 2 || c.rpb == 4))) return false;
  if (c.bins) {  // BinPlan: full-warp cfg plus sub-warp twins (sub 16 / 8, LDG) at N <= 32
    if (c.sub != 32 || c.tile != 32 || !c.ldg || lowp || c.max || c.split || c.swizzle || c.merge) return false;
    if (!kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg, 32) || N % c.vec != 0) return false;
    if (N <= 32)
      for (int sub : {16, 8}) {
        const KernelConfig s = bin_sub_config(c, sub, N);
        if (!kernels::pick_crc(s.cf, s.rpb, s.vec, s.ldg, sub) || N % s.vec != 0) return false;
      }
    return true;
  }
  if (c.merge)  // the set instantiated by kernels::pick_merge (gpu/merge_spmm.cuh): SUB 32 with CF 1/2/4/8 and VEC 1/2/4
                // (not CF 8 with VEC 4), SUB 16/8 with CF/VEC 1-2 (D-161); RPB 1/2/4/8/16. Low precision (O5): MODE 0
                // only (no matomic / mfix; pipe is rejected above), the same (CF, RPB, VEC, SUB) set
    return c.merge >= 1 && c.tile == 32 && !(lowp && (c.matomic || c.mfix)) && !c.max && !c.split && !c.swizzle && c.ldg &&
           (c.rpb == 1 || c.rpb == 2 || c.rpb == 4 || c.rpb == 8 || c.rpb == 16) &&
           (c.sub == 32 ? (c.cf == 1 || c.cf == 2 || c.cf == 4 || c.cf == 8) && (c.vec == 1 || c.vec == 2 || c.vec == 4) &&
                              !(c.cf == 8 && c.vec == 4)
                        : (c.sub == 16 || c.sub == 8) && (c.cf == 1 || c.cf == 2) && (c.vec == 1 || c.vec == 2)) &&
           N % c.vec == 0;
  if (c.tile != 32)
    return c.tile == 64 && !c.max && !lowp && !c.split && kernels::pick_crc_t64(c.cf, c.rpb, c.vec, c.ldg, c.sub) && N % c.vec == 0;
  if (c.max) return kernels::pick_crc_max(c.cf, c.rpb, c.vec, c.ldg, c.sub) && !lowp && !c.split && N % c.vec == 0;
  if (c.half) return kernels::pick_crc_lp<__half>(c.cf, c.rpb, c.vec, c.ldg, c.sub) && !c.split && N % c.vec == 0;
  if (c.bf16) return kernels::pick_crc_lp<__nv_bfloat16>(c.cf, c.rpb, c.vec, c.ldg, c.sub) && !c.split && N % c.vec == 0;
  return kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg, c.sub) && N % c.vec == 0;
}

// Launch geometry, also used by the benchmark to report grid/block/waves.
inline dim3 block_of(const KernelConfig& c) { return dim3(32, c.rpb); }
inline dim3 grid_of(const KernelConfig& c, int M, int N) {
  const int span = c.crc ? c.cols_per_block() : 32 * c.cf;
  const int rows = c.rows_per_block();
  return dim3((M + rows - 1) / rows, (N + span - 1) / span);
}

// Kernel function pointer for cudaFuncGetAttributes / occupancy queries.
inline const void* kernel_ptr(const KernelConfig& c) {
  if (c.crc && c.pipe != 0) return reinterpret_cast<const void*>(kernels::pick_crc_pipe(c.cf, c.rpb, c.vec, c.pipe));
  if (c.crc && c.half) return reinterpret_cast<const void*>(kernels::pick_crc_lp<__half>(c.cf, c.rpb, c.vec, c.ldg, c.sub));
  if (c.crc && c.bf16) return reinterpret_cast<const void*>(kernels::pick_crc_lp<__nv_bfloat16>(c.cf, c.rpb, c.vec, c.ldg, c.sub));
  if (c.crc && c.max) return reinterpret_cast<const void*>(kernels::pick_crc_max(c.cf, c.rpb, c.vec, c.ldg, c.sub));
  if (c.crc && c.tile == 64) return reinterpret_cast<const void*>(kernels::pick_crc_t64(c.cf, c.rpb, c.vec, c.ldg, c.sub));
  return c.crc ? reinterpret_cast<const void*>(kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg, c.sub))
               : reinterpret_cast<const void*>(kernels::pick_naive(c.cf));
}

// Launch one configuration. `perm` is required iff cfg.swizzle. Returns cudaErrorInvalidValue for
// an invalid configuration (see config_valid).
inline cudaError_t launch_gespmm(const KernelConfig& cfg, int M, int N, const int* rowptr, const int* colind,
                                 const float* val, const float* B, float* C, const int* perm = nullptr,
                                 cudaStream_t stream = 0) {
  if (!config_valid(cfg, N) || (cfg.swizzle && !perm) || cfg.split || cfg.bins || cfg.half || cfg.bf16 || cfg.merge)  // own launchers
    return cudaErrorInvalidValue;
  if (M == 0 || N == 0) return cudaSuccess;
  const dim3 grid = grid_of(cfg, M, N), block = block_of(cfg);
  if (cfg.crc)
    (cfg.pipe != 0 ? kernels::pick_crc_pipe(cfg.cf, cfg.rpb, cfg.vec, cfg.pipe)
     : cfg.max ? kernels::pick_crc_max(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg, cfg.sub)
     : cfg.tile == 64 ? kernels::pick_crc_t64(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg, cfg.sub)
                      : kernels::pick_crc(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg, cfg.sub))<<<grid, block, 0, stream>>>(
        M, N, rowptr, colind, val, B, C, cfg.swizzle ? perm : nullptr);
  else
    kernels::pick_naive(cfg.cf)<<<grid, block, 0, stream>>>(M, N, rowptr, colind, val, B, C);
  return cudaGetLastError();
}

// Gradient of C = max-aggregate(A, B) with respect to B (I-16), given C from the forward and dC.
// dB must be zero-initialised (the kernel accumulates into it).
inline cudaError_t launch_max_backward(int M, int N, const int* rowptr, const int* colind, const float* val,
                                       const float* B, const float* C, const float* dC, float* dB,
                                       cudaStream_t stream = 0) {
  if (M == 0 || N == 0) return cudaSuccess;
  constexpr int kRows = 8;  // warps (rows) per block
  kernels::max_backward<<<dim3((M + kRows - 1) / kRows, (N + 31) / 32), dim3(32, kRows), 0, stream>>>(
      M, N, rowptr, colind, val, B, C, dC, dB);
  return cudaGetLastError();
}

// Low-precision features (I-18 fp16, O5 bf16): same kernel, B and C as T = __half / __nv_bfloat16 (cfg.half /
// cfg.bf16 must match T). A's values and every sum stay fp32; C is rounded to T once per element.
template <typename T>
inline cudaError_t launch_gespmm_lp(const KernelConfig& cfg, int M, int N, const int* rowptr, const int* colind,
                                    const float* val, const T* B, T* C, const int* perm = nullptr,
                                    cudaStream_t stream = 0) {
  static_assert(std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>, "T must be __half or __nv_bfloat16");
  constexpr bool kHalf = std::is_same_v<T, __half>;
  if ((kHalf ? !cfg.half || cfg.bf16 : !cfg.bf16 || cfg.half) || !config_valid(cfg, N) || (cfg.swizzle && !perm))
    return cudaErrorInvalidValue;
  if (M == 0 || N == 0) return cudaSuccess;
  kernels::pick_crc_lp<T>(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg, cfg.sub)<<<grid_of(cfg, M, N), block_of(cfg), 0, stream>>>(
      M, N, rowptr, colind, val, B, C, cfg.swizzle ? perm : nullptr);
  return cudaGetLastError();
}
inline cudaError_t launch_gespmm_h(const KernelConfig& cfg, int M, int N, const int* rowptr, const int* colind,
                                   const float* val, const __half* B, __half* C, const int* perm = nullptr,
                                   cudaStream_t stream = 0) {
  return launch_gespmm_lp<__half>(cfg, M, N, rowptr, colind, val, B, C, perm, stream);
}

// ---------------------------------------------------------------- long-row split (I-20)
// One warp owns one row, so a single very long row can outlast every other warp (wiki-Talk: one
// 100,022-nonzero row is the whole 13.4 ms kernel, decision D-128). The plan cuts rows longer than
// kSplitChunk nonzeros into kSplitChunk-nonzero chunks, copied into a small CSR of their own (one
// virtual row per chunk). A split launch is three kernels on one stream, all using the unchanged
// crc kernel: (1) the short rows, through a row list (longest first when swizzled); (2) the chunks,
// each writing a partial row; (3) reduce_chunks, summing each long row's partials in a fixed order.
constexpr int kSplitChunk = 512;

class SplitPlan {
 public:
  SplitPlan() = default;
  SplitPlan(const SplitPlan&) = delete;
  SplitPlan& operator=(const SplitPlan&) = delete;
  ~SplitPlan() { release(); }

  // Built from the host CSR; max_n sizes the partial buffer. Returns build + upload time in ms (the
  // preprocessing cost, reported like the swizzle's).
  float build(int M, const int* rowptr, const int* colind, const float* val, int max_n) {
    release();
    const auto t0 = std::chrono::steady_clock::now();  // uploads are synchronous: this covers them
    std::vector<int> shorts, longs, off{0}, crow{0}, ccol;
    std::vector<float> cval;
    for (int i = 0; i < M; ++i) {
      const int lo = rowptr[i], hi = rowptr[i + 1];
      if (hi - lo <= kSplitChunk) {
        shorts.push_back(i);
        continue;
      }
      longs.push_back(i);
      for (int p = lo; p < hi; p += kSplitChunk) crow.push_back(crow.back() + std::min(kSplitChunk, hi - p));
      ccol.insert(ccol.end(), colind + lo, colind + hi);
      cval.insert(cval.end(), val + lo, val + hi);
      off.push_back(int(crow.size()) - 1);
    }
    std::vector<int> sorted = shorts;  // longest first, for split + swizzle
    std::stable_sort(sorted.begin(), sorted.end(),
                     [&](int a, int b) { return rowptr[a + 1] - rowptr[a] > rowptr[b + 1] - rowptr[b]; });
    n_short_ = int(shorts.size());
    n_long_ = int(longs.size());
    n_chunks_ = int(crow.size()) - 1;
    auto up = [](auto*& d, const auto& h) {
      if (h.empty()) return;
      cudaMalloc(&d, sizeof(h[0]) * h.size());
      cudaMemcpy(d, h.data(), sizeof(h[0]) * h.size(), cudaMemcpyHostToDevice);
    };
    up(short_, shorts);
    up(short_sorted_, sorted);
    if (n_long_) {
      up(long_, longs);
      up(off_, off);
      up(crow_, crow);
      up(ccol_, ccol);
      up(cval_, cval);
      cudaMalloc(&partial_, sizeof(float) * size_t(n_chunks_) * size_t(max_n));
    }
    max_n_ = max_n;
    return float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  int n_short() const { return n_short_; }
  int n_long() const { return n_long_; }
  int n_chunks() const { return n_chunks_; }
  int max_n() const { return max_n_; }
  const int* short_rows(bool sorted) const { return sorted ? short_sorted_ : short_; }

  // Enqueues the three kernels. The caller checks config_valid(cfg, N) and N <= max_n().
  void launch(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val, const float* B,
              float* C, cudaStream_t stream = 0) const {
    kernels::CrcFn fn = kernels::pick_crc(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg, cfg.sub);
    const dim3 block = block_of(cfg);
    if (n_short_)
      fn<<<grid_of(cfg, n_short_, N), block, 0, stream>>>(n_short_, N, rowptr, colind, val, B, C,
                                                           short_rows(cfg.swizzle));
    if (n_chunks_) {
      fn<<<grid_of(cfg, n_chunks_, N), block, 0, stream>>>(n_chunks_, N, crow_, ccol_, cval_, B, partial_, nullptr);
      kernels::reduce_chunks<<<dim3(n_long_, (N + 127) / 128), 128, 0, stream>>>(n_long_, N, long_, off_, partial_, C);
    }
  }

 private:
  void release() {
    for (void* p : {static_cast<void*>(short_), static_cast<void*>(short_sorted_), static_cast<void*>(long_),
                    static_cast<void*>(off_), static_cast<void*>(crow_), static_cast<void*>(ccol_),
                    static_cast<void*>(cval_), static_cast<void*>(partial_)})
      if (p) cudaFree(p);
    short_ = short_sorted_ = long_ = off_ = crow_ = ccol_ = nullptr;
    cval_ = partial_ = nullptr;
    n_short_ = n_long_ = n_chunks_ = 0;
  }
  int *short_ = nullptr, *short_sorted_ = nullptr, *long_ = nullptr, *off_ = nullptr, *crow_ = nullptr, *ccol_ = nullptr;
  float *cval_ = nullptr, *partial_ = nullptr;
  int n_short_ = 0, n_long_ = 0, n_chunks_ = 0, max_n_ = 0;
};

// ---------------------------------------------------------------- row binning (A1)
// Rows are binned by length: B1 0-8 (empty rows fold in: crc writes zeros), B2 9-16, B3 17-kSplitChunk,
// B4 longer (chunked exactly like SplitPlan). Each bin is sorted longest first. At N <= 32, B1 / B2 run on
// 8 / 16-lane sub-warps (bin_sub_config) and B3 on full warps; at N > 32 sub-warps are invalid, so B1-B3 are
// one longest-first launch (= split + swizzle). All launches reuse the crc kernel with a row list, on one
// stream in a fixed order, no atomics.
class BinPlan {
 public:
  BinPlan() = default;
  BinPlan(const BinPlan&) = delete;
  BinPlan& operator=(const BinPlan&) = delete;
  ~BinPlan() { release(); }

  // Built from the host CSR; max_n sizes the partial buffer. Returns build + upload time in ms.
  float build(int M, const int* rowptr, const int* colind, const float* val, int max_n) {
    release();
    const auto t0 = std::chrono::steady_clock::now();  // uploads are synchronous: this covers them
    std::vector<int> bin[4], longs, off{0}, crow{0}, ccol;  // bin[1..3] used
    std::vector<float> cval;
    for (int i = 0; i < M; ++i) {
      const int lo = rowptr[i], hi = rowptr[i + 1], len = hi - lo;
      if (len <= kSplitChunk) {
        bin[len <= 8 ? 1 : len <= 16 ? 2 : 3].push_back(i);
        continue;
      }
      longs.push_back(i);
      for (int p = lo; p < hi; p += kSplitChunk) crow.push_back(crow.back() + std::min(kSplitChunk, hi - p));
      ccol.insert(ccol.end(), colind + lo, colind + hi);
      cval.insert(cval.end(), val + lo, val + hi);
      off.push_back(int(crow.size()) - 1);
    }
    auto longest_first = [&](std::vector<int>& v) {  // ties keep row order
      std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return rowptr[a + 1] - rowptr[a] > rowptr[b + 1] - rowptr[b]; });
    };
    std::vector<int> all;
    for (int b = 1; b <= 3; ++b) all.insert(all.end(), bin[b].begin(), bin[b].end());
    longest_first(all);
    for (int b = 1; b <= 3; ++b) longest_first(bin[b]);
    for (int b = 1; b <= 3; ++b) n_bin_[b] = int(bin[b].size());
    n_all_ = int(all.size());
    n_long_ = int(longs.size());
    n_chunks_ = int(crow.size()) - 1;
    auto up = [](auto*& d, const auto& h) {
      if (h.empty()) return;
      cudaMalloc(&d, sizeof(h[0]) * h.size());
      cudaMemcpy(d, h.data(), sizeof(h[0]) * h.size(), cudaMemcpyHostToDevice);
    };
    for (int b = 1; b <= 3; ++b) up(bin_[b], bin[b]);
    up(all_short_sorted_, all);
    if (n_long_) {
      up(long_, longs);
      up(off_, off);
      up(crow_, crow);
      up(ccol_, ccol);
      up(cval_, cval);
      cudaMalloc(&partial_, sizeof(float) * size_t(n_chunks_) * size_t(max_n));
    }
    max_n_ = max_n;
    return float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  int n_bin(int b) const { return n_bin_[b]; }  // b = 1..3
  int n_all_short() const { return n_all_; }
  int n_long() const { return n_long_; }
  int n_chunks() const { return n_chunks_; }
  int max_n() const { return max_n_; }

  // Enqueues the launches, in this order: chunks (B4), then N <= 32: B3 (cfg), B2 (sub 16), B1 (sub 8);
  // N > 32: all short rows in one cfg launch; last reduce_chunks. Empty lists are skipped. The caller
  // checks config_valid(cfg, N) with cfg.bins and N <= max_n().
  void launch(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val, const float* B,
              float* C, cudaStream_t stream = 0) const {
    KernelConfig c = cfg;
    c.bins = false;
    const kernels::CrcFn fn = kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg, 32);
    const dim3 block = block_of(c);
    if (n_chunks_)
      fn<<<grid_of(c, n_chunks_, N), block, 0, stream>>>(n_chunks_, N, crow_, ccol_, cval_, B, partial_, nullptr);
    if (N > 32) {
      if (n_all_)
        fn<<<grid_of(c, n_all_, N), block, 0, stream>>>(n_all_, N, rowptr, colind, val, B, C, all_short_sorted_);
    } else {
      if (n_bin_[3])
        fn<<<grid_of(c, n_bin_[3], N), block, 0, stream>>>(n_bin_[3], N, rowptr, colind, val, B, C, bin_[3]);
      for (int b = 2; b >= 1; --b) {
        if (!n_bin_[b]) continue;
        const int sub = b == 2 ? 16 : 8;
        const KernelConfig s = bin_sub_config(c, sub, N);
        kernels::pick_crc(s.cf, s.rpb, s.vec, s.ldg, sub)<<<grid_of(s, n_bin_[b], N), block_of(s), 0, stream>>>(
            n_bin_[b], N, rowptr, colind, val, B, C, bin_[b]);
      }
    }
    if (n_chunks_)
      kernels::reduce_chunks<<<dim3(n_long_, (N + 127) / 128), 128, 0, stream>>>(n_long_, N, long_, off_, partial_, C);
  }

 private:
  void release() {
    for (void* p : {static_cast<void*>(bin_[1]), static_cast<void*>(bin_[2]), static_cast<void*>(bin_[3]),
                    static_cast<void*>(all_short_sorted_), static_cast<void*>(long_), static_cast<void*>(off_),
                    static_cast<void*>(crow_), static_cast<void*>(ccol_), static_cast<void*>(cval_),
                    static_cast<void*>(partial_)})
      if (p) cudaFree(p);
    bin_[0] = bin_[1] = bin_[2] = bin_[3] = nullptr;
    all_short_sorted_ = long_ = off_ = crow_ = ccol_ = nullptr;
    cval_ = partial_ = nullptr;
    n_bin_[0] = n_bin_[1] = n_bin_[2] = n_bin_[3] = 0;
    n_all_ = n_long_ = n_chunks_ = 0;
  }
  int* bin_[4] = {nullptr, nullptr, nullptr, nullptr};
  int *all_short_sorted_ = nullptr, *long_ = nullptr, *off_ = nullptr, *crow_ = nullptr, *ccol_ = nullptr;
  float *cval_ = nullptr, *partial_ = nullptr;
  int n_bin_[4] = {0, 0, 0, 0};
  int n_all_ = 0, n_long_ = 0, n_chunks_ = 0, max_n_ = 0;
};

// Row swizzle (Sputnik): row ids sorted by length, longest first. Warps then take rows in that
// order, so long rows start first and rows of similar length share a block.
class RowPerm {
 public:
  RowPerm() = default;
  RowPerm(const RowPerm&) = delete;
  RowPerm& operator=(const RowPerm&) = delete;
  ~RowPerm() { release(); }

  // Builds the permutation on the device; returns the build time in ms (the preprocessing cost).
  // max_len bounds the radix sort's key bits.
  float build(const int* d_rowptr, int M, int max_len, cudaStream_t stream = 0) {
    release();
    M_ = M;
    if (M == 0) return 0;
    int end_bit = 1;
    while (end_bit < 31 && (1 << end_bit) <= max_len) ++end_bit;
    cudaMalloc(&keys_in_, sizeof(int) * M);
    cudaMalloc(&keys_out_, sizeof(int) * M);
    cudaMalloc(&ids_in_, sizeof(int) * M);
    cudaMalloc(&perm_, sizeof(int) * M);
    size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortPairsDescending(nullptr, tmp_bytes, keys_in_, keys_out_, ids_in_, perm_, M, 0,
                                              end_bit, stream);
    cudaMalloc(&tmp_, tmp_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    kernels::row_lengths<<<(M + 255) / 256, 256, 0, stream>>>(M, d_rowptr, keys_in_, ids_in_);
    cub::DeviceRadixSort::SortPairsDescending(tmp_, tmp_bytes, keys_in_, keys_out_, ids_in_, perm_, M, 0, end_bit,
                                              stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms;
  }
  const int* perm() const { return perm_; }
  bool ok() const { return M_ == 0 || perm_ != nullptr; }

 private:
  void release() {
    for (void* p : {static_cast<void*>(keys_in_), static_cast<void*>(keys_out_), static_cast<void*>(ids_in_),
                    static_cast<void*>(perm_), tmp_})
      if (p) cudaFree(p);
    keys_in_ = keys_out_ = ids_in_ = perm_ = nullptr;
    tmp_ = nullptr;
  }
  int M_ = 0;
  int *keys_in_ = nullptr, *keys_out_ = nullptr, *ids_in_ = nullptr, *perm_ = nullptr;
  void* tmp_ = nullptr;
};

}  // namespace gespmm
