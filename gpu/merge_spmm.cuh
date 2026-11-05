// Merge-path SpMM (Phase 3, decision log D-159): every warp gets the same amount of work (rows +
// nonzeros of the merged CSR work list, include/merge_path.hpp) instead of the same number of rows, so
// a long row is shared by many warps and skew no longer decides the kernel's length.
//
// Three kernels on one stream, all deterministic:
//   merge_partition  once per matrix (MergePlan::build): the work-list coordinate of every segment
//                    boundary, so the SpMM itself does no searching. Timed as preprocessing.
//   merge_spmm       one warp per (segment, column block). The warp stages up to 32 nonzeros at a time
//                    with one coalesced load per lane and broadcasts them with shuffles (the paper's CRC,
//                    in registers), keeps CF * VEC running sums per lane (the paper's CWM), writes every
//                    row that ends in its segment with "=", and writes the unfinished last row to its
//                    carry slot.
//   merge_fixup      adds each row's carries into C in segment order, so the sum is the same on every run.
#pragma once
#include <climits>
#include <cuda_runtime.h>

#include "gespmm.cuh"
#include "merge_path.hpp"

namespace gespmm {
namespace kernels {

__global__ void merge_partition(int S, int M, int nnz, const int* __restrict__ rowptr, int2* __restrict__ coord) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s > S) return;
  const merge::Coord c = merge::search(merge::segment_start(s, S, M, nnz), rowptr, M, nnz);
  coord[s] = make_int2(c.row, c.nz);
}

// SUB = lanes per segment (D-161): 32, or 16 / 8 so a warp works on 2 / 4 segments when N is small
// and a full warp would leave lanes without columns (the merge-path twin of sub-warp rows, I-13). Each
// group of SUB lanes runs its own segment: its own row counter, its own shuffles (masked to the group,
// width SUB). With SUB = 32 this is exactly the one-segment-per-warp kernel.
template <int CF, int RPB, int VEC, bool LDG, int SUB = 32>
__global__ void __launch_bounds__(32 * RPB)
merge_spmm(int S, int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
           const float* __restrict__ val, const float* __restrict__ B, float* __restrict__ C,
           const int2* __restrict__ coord, float* __restrict__ carry, int* __restrict__ carry_row) {
  static_assert(SUB == 32 || SUB == 16 || SUB == 8, "SUB must be 32, 16 or 8");
  using V = typename VecT<VEC>::type;
  constexpr int kGroups = 32 / SUB;
  constexpr int kCols = SUB * CF * VEC;
  // SUB = 32 spelled out as constants: the compiler can't know blockDim.x == 32, so threadIdx.x / 32
  // and the mask would stay runtime values (register-mask shuffles, extra index math), which cost the
  // full-warp kernel 2-8% in job 322654 (D-161).
  const int lane = SUB == 32 ? int(threadIdx.x) : int(threadIdx.x % SUB);
  const int grp = SUB == 32 ? 0 : int(threadIdx.x / SUB);
  const unsigned mask = SUB == 32 ? 0xffffffffu : unsigned(((1ull << SUB) - 1ull) << (grp * SUB));  // this segment's lanes
  const int s = (blockIdx.x * RPB + threadIdx.y) * kGroups + grp;
  if (s >= S) return;  // a group's lanes leave together; shuffles below only involve the group
  const int col0 = blockIdx.y * kCols + lane * VEC;
  const bool full = (blockIdx.y + 1) * kCols <= N;
  const int2 c0 = coord[s], c1 = coord[s + 1];

  float acc[CF * VEC];
#pragma unroll
  for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  auto flush = [&](float* row) {  // row points at this lane's first column; resets the sums
#pragma unroll
    for (int c = 0; c < CF; ++c)
      if (full || col0 + SUB * VEC * c < N) store_vec(row + SUB * VEC * c, acc + c * VEC, static_cast<V*>(nullptr));
#pragma unroll
    for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  };

  int r = c0.x;   // current row (uniform across the group)
  int rb = c0.x;  // first row of the row-end window (uniform across the group)
  // Row ends come from registers: lane i holds rowptr[rb + i + 1], refilled once per SUB rows.
  auto fill = [&] { return rb + lane < c1.x ? load<LDG>(rowptr + rb + lane + 1) : INT_MAX; };
  int my_end = fill();
  auto end_of = [&](int row) { return __shfl_sync(mask, my_end, row - rb, SUB); };
  int row_end = r < c1.x ? end_of(r) : INT_MAX;  // only rows < c1.x flush in the loop
  for (int base = c0.y; base < c1.y; base += SUB) {
    const int cnt = min(SUB, c1.y - base);
    int my_col = 0;
    float my_val = 0.0f;
    if (lane < cnt) {  // one coalesced load of up to SUB nonzeros
      my_col = load<LDG>(colind + base + lane);
      my_val = load<LDG>(val + base + lane);
    }
    for (int k = 0; k < cnt; ++k) {
      const int p = base + k;
      while (r < c1.x && row_end <= p) {  // rows that end before nonzero p, empty rows included
        flush(C + size_t(r) * N + col0);
        ++r;
        if (r - rb == SUB) {  // window used up: all lanes of the group reload
          rb = r;
          my_end = fill();
        }
        row_end = r < c1.x ? end_of(r) : INT_MAX;
      }
      const int j = __shfl_sync(mask, my_col, k, SUB);
      const float a = __shfl_sync(mask, my_val, k, SUB);
      const float* b = B + size_t(j) * N + col0;
#pragma unroll
      for (int c = 0; c < CF; ++c)
        if (full || col0 + SUB * VEC * c < N) fma_vec(acc + c * VEC, a, load<LDG>(reinterpret_cast<const V*>(b + SUB * VEC * c)));
    }
  }
  while (r < c1.x) {  // rows that end after the segment's last nonzero (and empty rows)
    flush(C + size_t(r) * N + col0);
    ++r;
  }
  int cr = -1;  // the unfinished last row, if this segment holds any of its nonzeros
  if (c1.x < M && (c1.x == c0.x ? c0.y : rowptr[c1.x]) < c1.y) {
    flush(carry + size_t(s) * N + col0);
    cr = c1.x;
  }
  if (lane == 0 && blockIdx.y == 0) carry_row[s] = cr;
}

// One block per segment: the first segment of each run of carries for the same row sums that run in
// segment order and adds it to the row (its owner, a later segment, wrote the rest with "=").
__global__ void merge_fixup(int S, int N, const int* __restrict__ carry_row, const float* __restrict__ carry,
                            float* __restrict__ C) {
  const int s = blockIdx.x;
  const int r = carry_row[s];
  if (r < 0 || (s > 0 && carry_row[s - 1] == r)) return;
  for (int col = blockIdx.y * blockDim.x + threadIdx.x; col < N; col += gridDim.y * blockDim.x) {
    float sum = 0.0f;
    for (int t = s; t < S && carry_row[t] == r; ++t) sum += carry[size_t(t) * N + col];
    C[size_t(r) * N + col] += sum;
  }
}

using MergeFn = void (*)(int, int, int, const int*, const int*, const float*, const float*, float*, const int2*,
                         float*, int*);

template <int CF, int RPB, int SUB>
MergeFn pick_merge_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, SUB>;
    case 2: return &merge_spmm<CF, RPB, 2, true, SUB>;
    case 4: return SUB == 32 ? &merge_spmm<CF, RPB, 4, true, 32> : nullptr;
    default: return nullptr;
  }
}

template <int SUB>
MergeFn pick_merge_sub(int cf, int rpb, int vec) {
  if (rpb != 4 && rpb != 8) return nullptr;
  switch (cf) {
    case 1: return rpb == 4 ? pick_merge_vec<1, 4, SUB>(vec) : pick_merge_vec<1, 8, SUB>(vec);
    case 2: return rpb == 4 ? pick_merge_vec<2, 4, SUB>(vec) : pick_merge_vec<2, 8, SUB>(vec);
    case 4: return SUB == 32 ? (rpb == 4 ? pick_merge_vec<4, 4, 32>(vec) : pick_merge_vec<4, 8, 32>(vec)) : nullptr;
    default: return nullptr;
  }
}

// Instantiated: SUB 32 with CF 1 / 2 / 4 and VEC 1 / 2 / 4; SUB 16 / 8 with CF 1 / 2 and VEC 1 / 2;
// RPB (warps per block) 4 / 8; read-only loads.
inline MergeFn pick_merge(int cf, int rpb, int vec, int sub = 32) {
  switch (sub) {
    case 32: return pick_merge_sub<32>(cf, rpb, vec);
    case 16: return pick_merge_sub<16>(cf, rpb, vec);
    case 8: return pick_merge_sub<8>(cf, rpb, vec);
    default: return nullptr;
  }
}

}  // namespace kernels

// The SpMM kernel a merge config launches, for cudaFuncGetAttributes / occupancy queries (bench_gpu).
inline const void* merge_kernel_ptr(const KernelConfig& c) {
  return reinterpret_cast<const void*>(kernels::pick_merge(c.cf, c.rpb, c.vec, c.sub));
}

// Per-matrix state of the merge-path kernel: segment boundaries and the carry buffer.
class MergePlan {
 public:
  MergePlan() = default;
  MergePlan(const MergePlan&) = delete;
  MergePlan& operator=(const MergePlan&) = delete;
  ~MergePlan() { release(); }

  // d_rowptr is the device CSR row pointer; items = rows + nonzeros per segment (per warp); max_n sizes
  // the carry buffer (segments x max_n floats). Returns the partition time in ms (preprocessing).
  float build(int M, int nnz, const int* d_rowptr, int items, int max_n, cudaStream_t stream = 0) {
    release();
    M_ = M;
    items_ = items;
    const long long L = (long long)M + nnz;
    S_ = L == 0 ? 0 : int((L + items - 1) / items);
    if (S_ == 0) return 0.0f;
    cudaMalloc(&coord_, sizeof(int2) * size_t(S_ + 1));
    cudaMalloc(&carry_, sizeof(float) * size_t(S_) * size_t(max_n));
    cudaMalloc(&carry_row_, sizeof(int) * size_t(S_));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    kernels::merge_partition<<<(S_ + 1 + 255) / 256, 256, 0, stream>>>(S_, M, nnz, d_rowptr, coord_);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    max_n_ = max_n;
    return ms;
  }
  int segments() const { return S_; }
  int items() const { return items_; }
  int max_n() const { return max_n_; }

  // Enqueues the SpMM and the fix-up. The caller checks config_valid(cfg, N) and N <= max_n().
  void launch(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val, const float* B,
              float* C, cudaStream_t stream = 0) const {
    if (S_ == 0 || N == 0) return;
    kernels::MergeFn fn = kernels::pick_merge(cfg.cf, cfg.rpb, cfg.vec, cfg.sub);
    const int cols = cfg.sub * cfg.cf * cfg.vec, per_block = cfg.rpb * (32 / cfg.sub);  // segments per block
    fn<<<dim3((S_ + per_block - 1) / per_block, (N + cols - 1) / cols), dim3(32, cfg.rpb), 0, stream>>>(
        S_, M_, N, rowptr, colind, val, B, C, coord_, carry_, carry_row_);
    kernels::merge_fixup<<<dim3(S_, (N + 127) / 128), 128, 0, stream>>>(S_, N, carry_row_, carry_, C);
  }

 private:
  void release() {
    for (void* p : {static_cast<void*>(coord_), static_cast<void*>(carry_), static_cast<void*>(carry_row_)})
      if (p) cudaFree(p);
    coord_ = nullptr;
    carry_ = nullptr;
    carry_row_ = nullptr;
    S_ = 0;
  }
  int M_ = 0, S_ = 0, items_ = 0, max_n_ = 0;
  int2* coord_ = nullptr;
  float* carry_ = nullptr;
  int* carry_row_ = nullptr;
};

}  // namespace gespmm
