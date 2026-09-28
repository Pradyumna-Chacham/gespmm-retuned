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
#include <cstdint>
#include <string>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

namespace gespmm {

struct KernelConfig {
  bool crc = true;
  int cf = 2;    // 1, 2, 4, 8
  int rpb = 8;   // 1, 2, 4, 8, 16
  int vec = 1;   // 1, 2, 4
  bool ldg = true;
  bool swizzle = false;

  // Columns covered by one block column.
  int cols_per_block() const { return 32 * cf * vec; }

  std::string name() const {
    if (!crc) return "naive_cf" + std::to_string(cf) + "_rpb" + std::to_string(rpb);
    return "crc_cf" + std::to_string(cf) + "_rpb" + std::to_string(rpb) + "_v" + std::to_string(vec) +
           "_ldg" + std::to_string(int(ldg)) + "_sw" + std::to_string(int(swizzle));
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
template <int CF, int RPB, int VEC, bool LDG, bool TRACE = false>
__global__ void __launch_bounds__(32 * RPB)
crc(int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
    const float* __restrict__ val, const float* __restrict__ B, float* __restrict__ C,
    const int* __restrict__ perm) {
  using V = typename VecT<VEC>::type;
  __shared__ int tile_col[RPB * 32];
  __shared__ float tile_val[RPB * 32];

  const int lane = threadIdx.x, warp = threadIdx.y;
  const int slot = blockIdx.x * RPB + warp;
  if (slot >= M) return;  // whole warp leaves together; only warp-level sync is used below
  unsigned long long t_start = 0;
  if constexpr (TRACE) t_start = global_ns();
  const int row = perm ? perm[slot] : slot;
  int* tcol = tile_col + warp * 32;
  float* tval = tile_val + warp * 32;

  constexpr int kColsPerBlock = 32 * CF * VEC;
  const int col0 = blockIdx.y * kColsPerBlock + lane * VEC;  // first column of this lane's c=0 vector
  // All block columns except possibly the last are fully inside N: no bounds checks there.
  const bool full = (blockIdx.y + 1) * kColsPerBlock <= N;

  float acc[CF * VEC];
#pragma unroll
  for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;

  const int lo = load<LDG>(rowptr + row), hi = load<LDG>(rowptr + row + 1);
  for (int base = lo; base < hi; base += 32) {
    // Phase 1: coalesced load of up to 32 nonzeros, one per lane.
    const int p = base + lane;
    if (p < hi) {
      tcol[lane] = load<LDG>(colind + p);
      tval[lane] = load<LDG>(val + p);
    }
    __syncwarp();
    // Phase 2: every lane walks the tile; each nonzero feeds CF*VEC output columns.
    const int count = min(32, hi - base);
    for (int kk = 0; kk < count; ++kk) {
      const float a = tval[kk];
      const float* b = B + size_t(tcol[kk]) * N + col0;
#pragma unroll
      for (int c = 0; c < CF; ++c) {
        // With N % VEC == 0 and col a multiple of VEC, col < N implies the whole vector is in range.
        if (full || col0 + 32 * VEC * c < N)
          fma_vec(acc + c * VEC, a, load<LDG>(reinterpret_cast<const V*>(b + 32 * VEC * c)));
      }
    }
    __syncwarp();  // the tile is overwritten by the next iteration
  }

  float* out = C + size_t(row) * N + col0;
#pragma unroll
  for (int c = 0; c < CF; ++c)
    if (full || col0 + 32 * VEC * c < N) store_vec(out + 32 * VEC * c, acc + c * VEC, static_cast<V*>(nullptr));
  if constexpr (TRACE) {
    __syncwarp();
    if (lane == 0 && blockIdx.y == 0 && g_trace) g_trace[slot] = TraceRec{t_start, global_ns(), row, hi - lo, sm_id(), 0};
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

inline CrcFn pick_crc(int cf, int rpb, int vec, bool ldg) {
  switch (cf) {
    case 1: return pick_rpb<1>(rpb, vec, ldg);
    case 2: return pick_rpb<2>(rpb, vec, ldg);
    case 4: return pick_rpb<4>(rpb, vec, ldg);
    case 8: return pick_rpb<8>(rpb, vec, ldg);
  }
  return nullptr;
}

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

// Is this configuration valid for this N? (VEC must divide N; naive has no VEC/LDG/swizzle.)
inline bool config_valid(const KernelConfig& c, int N) {
  if (!c.crc) return kernels::pick_naive(c.cf) && c.rpb >= 1 && c.rpb <= 32 && c.vec == 1 && !c.swizzle;
  return kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg) && N % c.vec == 0;
}

// Launch geometry, also used by the benchmark to report grid/block/waves.
inline dim3 block_of(const KernelConfig& c) { return dim3(32, c.rpb); }
inline dim3 grid_of(const KernelConfig& c, int M, int N) {
  const int span = c.crc ? c.cols_per_block() : 32 * c.cf;
  return dim3((M + c.rpb - 1) / c.rpb, (N + span - 1) / span);
}

// Kernel function pointer for cudaFuncGetAttributes / occupancy queries.
inline const void* kernel_ptr(const KernelConfig& c) {
  return c.crc ? reinterpret_cast<const void*>(kernels::pick_crc(c.cf, c.rpb, c.vec, c.ldg))
               : reinterpret_cast<const void*>(kernels::pick_naive(c.cf));
}

// Launch one configuration. `perm` is required iff cfg.swizzle. Returns cudaErrorInvalidValue for
// an invalid configuration (see config_valid).
inline cudaError_t launch_gespmm(const KernelConfig& cfg, int M, int N, const int* rowptr, const int* colind,
                                 const float* val, const float* B, float* C, const int* perm = nullptr,
                                 cudaStream_t stream = 0) {
  if (!config_valid(cfg, N) || (cfg.swizzle && !perm)) return cudaErrorInvalidValue;
  if (M == 0 || N == 0) return cudaSuccess;
  const dim3 grid = grid_of(cfg, M, N), block = block_of(cfg);
  if (cfg.crc)
    kernels::pick_crc(cfg.cf, cfg.rpb, cfg.vec, cfg.ldg)<<<grid, block, 0, stream>>>(
        M, N, rowptr, colind, val, B, C, cfg.swizzle ? perm : nullptr);
  else
    kernels::pick_naive(cfg.cf)<<<grid, block, 0, stream>>>(M, N, rowptr, colind, val, B, C);
  return cudaGetLastError();
}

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
