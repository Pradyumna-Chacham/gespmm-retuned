// Our implementation of GE-SpMM (Huang et al., SC'20), written from the paper's Algorithms 1-3.
//
//   C[M x N] = A[M x K] (CSR) * B[K x N], all row-major, fp32.
//
// Mapping (same as the paper): one warp per sparse row, blockDim = (32, RPB), so a block holds
// RPB rows. Lane `l` of the warp owns output columns base + l + 32*c for c < CF.
//
//   naive  (Algorithm 1): every lane reads colind/val[p] itself, so a warp issues broadcast-like
//          loads of the same element. With CF > 1 this is "CWM without CRC", an ablation point.
//   crc    (Algorithms 2+3): the warp loads 32 nonzeros of its row at once (coalesced) into a
//          per-warp shared-memory tile, then all lanes walk the tile. CF > 1 adds CWM.
//
// Differences from the original code (legacy_kernels.cuh), none of which change the algorithm:
//   - CF and RPB are template parameters instead of five copy-pasted kernels;
//   - B/C offsets are 64-bit (the original overflows once max(M,K) * N > 2^31);
//   - the tile stores raw column indices; the multiply by N happens in 64-bit at use;
//   - static shared memory sized from RPB.
// Planned extensions (fall break): VEC (float2/float4), LDG toggle, row swizzle.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <cuda_runtime.h>

namespace gespmm {

struct KernelConfig {
  bool crc = true;
  int cf = 2;   // 1, 2, 4, 8
  int rpb = 8;  // rows (warps) per block: 1, 2, 4, 8, 16

  std::string name() const {
    return std::string(crc ? "crc" : "naive") + "_cf" + std::to_string(cf) + "_rpb" + std::to_string(rpb);
  }
};

namespace kernels {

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

template <int CF, int RPB>
__global__ void __launch_bounds__(32 * RPB)
crc(int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
    const float* __restrict__ val, const float* __restrict__ B, float* __restrict__ C) {
  __shared__ int tile_col[RPB * 32];
  __shared__ float tile_val[RPB * 32];

  const int lane = threadIdx.x, warp = threadIdx.y;
  const int row = blockIdx.x * RPB + warp;
  if (row >= M) return;  // whole warp leaves together; only warp-level sync is used below
  int* tcol = tile_col + warp * 32;
  float* tval = tile_val + warp * 32;

  const int col0 = blockIdx.y * (32 * CF) + lane;
  // Every block column except possibly the last covers 32*CF valid columns: skip bounds checks.
  const bool full = (blockIdx.y + 1) * (32 * CF) <= N;

  float acc[CF];
#pragma unroll
  for (int c = 0; c < CF; ++c) acc[c] = 0.0f;

  const int lo = rowptr[row], hi = rowptr[row + 1];
  for (int base = lo; base < hi; base += 32) {
    // Phase 1: coalesced load of up to 32 nonzeros, one per lane.
    const int p = base + lane;
    if (p < hi) {
      tcol[lane] = colind[p];
      tval[lane] = val[p];
    }
    __syncwarp();
    // Phase 2: every lane walks the tile; each nonzero feeds CF output columns.
    const int count = min(32, hi - base);
    if (full) {
      for (int kk = 0; kk < count; ++kk) {
        const float a = tval[kk];
        const float* b = B + size_t(tcol[kk]) * N + col0;
#pragma unroll
        for (int c = 0; c < CF; ++c) acc[c] += a * b[32 * c];
      }
    } else {
      for (int kk = 0; kk < count; ++kk) {
        const float a = tval[kk];
        const float* b = B + size_t(tcol[kk]) * N + col0;
#pragma unroll
        for (int c = 0; c < CF; ++c)
          if (col0 + 32 * c < N) acc[c] += a * b[32 * c];
      }
    }
    __syncwarp();  // tile is overwritten by the next iteration
  }

  float* out = C + size_t(row) * N + col0;
#pragma unroll
  for (int c = 0; c < CF; ++c)
    if (full || col0 + 32 * c < N) out[32 * c] = acc[c];
}

}  // namespace kernels

// Launch one configuration. Returns cudaErrorInvalidValue for an unsupported (cf, rpb).
inline cudaError_t launch_gespmm(const KernelConfig& cfg, int M, int N, const int* rowptr, const int* colind,
                                 const float* val, const float* B, float* C, cudaStream_t stream = 0) {
  if (M == 0 || N == 0) return cudaSuccess;
  const dim3 block(32, cfg.rpb);
  const dim3 grid((M + cfg.rpb - 1) / cfg.rpb, (N + 32 * cfg.cf - 1) / (32 * cfg.cf));

#define GESPMM_NAIVE(CF) kernels::naive<CF><<<grid, block, 0, stream>>>(M, N, rowptr, colind, val, B, C)
#define GESPMM_CRC(CF, RPB) kernels::crc<CF, RPB><<<grid, block, 0, stream>>>(M, N, rowptr, colind, val, B, C)
#define GESPMM_CRC_RPB(CF)                                  \
  switch (cfg.rpb) {                                        \
    case 1: GESPMM_CRC(CF, 1); break;                       \
    case 2: GESPMM_CRC(CF, 2); break;                       \
    case 4: GESPMM_CRC(CF, 4); break;                       \
    case 8: GESPMM_CRC(CF, 8); break;                       \
    case 16: GESPMM_CRC(CF, 16); break;                     \
    default: return cudaErrorInvalidValue;                  \
  }

  if (cfg.rpb < 1 || cfg.rpb > 32) return cudaErrorInvalidValue;
  if (!cfg.crc) {
    switch (cfg.cf) {
      case 1: GESPMM_NAIVE(1); break;
      case 2: GESPMM_NAIVE(2); break;
      case 4: GESPMM_NAIVE(4); break;
      case 8: GESPMM_NAIVE(8); break;
      default: return cudaErrorInvalidValue;
    }
  } else {
    switch (cfg.cf) {
      case 1: GESPMM_CRC_RPB(1); break;
      case 2: GESPMM_CRC_RPB(2); break;
      case 4: GESPMM_CRC_RPB(4); break;
      case 8: GESPMM_CRC_RPB(8); break;
      default: return cudaErrorInvalidValue;
    }
  }
#undef GESPMM_CRC_RPB
#undef GESPMM_CRC
#undef GESPMM_NAIVE
  return cudaGetLastError();
}

}  // namespace gespmm
