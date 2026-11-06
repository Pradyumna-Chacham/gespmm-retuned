// Merge-path SpMM (Phase 3, decision log D-159): every warp gets the same amount of work (rows +
// nonzeros of the merged CSR work list, include/merge_path.hpp) instead of the same number of rows, so
// a long row is shared by many warps and skew no longer decides the kernel's length.
//
// Two kernels on one stream (plus a tiny metadata kernel at build), all deterministic:
//   merge_meta       once per matrix, after merge_partition: per segment, its tail run and head run (the
//                    rows it takes part in finishing), from the helpers in include/merge_path.hpp.
//   merge_partition  once per matrix (MergePlan::build): the work-list coordinate of every segment
//                    boundary, so the SpMM itself does no searching. Timed as preprocessing.
//   merge_spmm       one warp per (segment, column block). The warp stages up to 32 nonzeros at a time
//                    with one coalesced load per lane and broadcasts them with shuffles (the paper's CRC,
//                    in registers), keeps CF * VEC running sums per lane (the paper's CWM), writes every
//                    row that ends in its segment with "=", and writes the unfinished last row to its
//                    carry slot. A row carried across segments has participants: the segments that write
//                    a carry for it and its owner. Each increments a per-(run, column block) counter
//                    after its writes; the last to arrive adds the carries into C in segment order, so the
//                    sum is the same on every run. Nobody waits (no deadlock, no scheduling assumption).
#pragma once
#include <climits>
#include <cstdio>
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

__global__ void merge_meta(int S, int M, int nnz, const int* __restrict__ rowptr, const int2* __restrict__ coord,
                           int4* __restrict__ meta) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S) return;
  const merge::Coord c0{coord[s].x, coord[s].y}, c1{coord[s + 1].x, coord[s + 1].y};
  const merge::Run t = merge::tail_run(c0, c1, rowptr, S, M, nnz);
  meta[s] = make_int4(t.row, t.first, t.owner, merge::head_first(s, c0, c1, rowptr, S, M, nnz));
}

// SUB = lanes per segment (D-161): 32, or 16 / 8 so a warp works on 2 / 4 segments when N is small
// and a full warp would leave lanes without columns (the merge-path twin of sub-warp rows, I-13). Each
// group of SUB lanes runs its own segment: its own row counter, its own shuffles (masked to the group,
// width SUB). With SUB = 32 this is exactly the one-segment-per-warp kernel.
template <int CF, int RPB, int VEC, bool LDG, int SUB = 32, bool ATOMIC = false>
__global__ void __launch_bounds__(32 * RPB)
merge_spmm(int S, int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
           const float* __restrict__ val, const float* __restrict__ B, float* __restrict__ C,
           const int2* __restrict__ coord, float* __restrict__ carry, const int4* __restrict__ meta,
           int* __restrict__ counters) {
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
  const int4 m = meta[s];  // {tail row, tail first, tail owner, head first}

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
  // ATOMIC ablation: add the sums into row (scalar atomicAdd, same guards as flush); resets them.
  auto flush_atomic = [&](float* row) {
#pragma unroll
    for (int c = 0; c < CF; ++c)
      if (full || col0 + SUB * VEC * c < N)
#pragma unroll
        for (int v = 0; v < VEC; ++v) atomicAdd(row + SUB * VEC * c + v, acc[c * VEC + v]);
#pragma unroll
    for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  };
  // A row that ends in this segment. ATOMIC: the head row (started in an earlier segment) is added.
  auto flush_row = [&](int row) {
    if constexpr (ATOMIC) {
      if (row == c0.x && m.w >= 0) {
        flush_atomic(C + size_t(row) * N + col0);
        return;
      }
    }
    flush(C + size_t(row) * N + col0);
  };

  int r = c0.x;  // current row (uniform across the group)
  int row_end = r < M ? load<LDG>(rowptr + r + 1) : INT_MAX;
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
        flush_row(r);
        ++r;
        row_end = r < M ? load<LDG>(rowptr + r + 1) : INT_MAX;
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
    flush_row(r);
    ++r;
  }
  if constexpr (ATOMIC) {
    if (m.x >= 0) flush_atomic(C + size_t(m.x) * N + col0);  // the unfinished last row: added, no carry
    return;  // no arrive calls
  }
  if (m.x >= 0) flush(carry + size_t(s) * N + col0);  // the unfinished last row (tail run)

  // Segments first .. owner-1 carry for `row`, `owner` writes its part with "=". Every participant calls
  // this after its writes (all lanes of the group); the last to arrive adds the carries into the row.
  auto arrive = [&](int first, int owner, int row) {
    __threadfence();  // this lane's C / carry stores are visible device-wide
    __syncwarp(mask);
    int* cnt = counters + size_t(first) * gridDim.y + blockIdx.y;
    int old = 0;
    if (lane == 0) old = atomicAdd(cnt, 1);
    old = __shfl_sync(mask, old, 0, SUB);
    if (old == owner - first) {  // last of owner - first + 1 participants
      __threadfence();
#pragma unroll
      for (int c = 0; c < CF; ++c)
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          const int col = col0 + SUB * VEC * c + v;
          if (col < N) {
            float sum = 0.0f;
            for (int t = first; t < owner; ++t) sum += __ldcg(carry + size_t(t) * N + col);
            float* cr = C + size_t(row) * N + col;
            *cr = __ldcg(cr) + sum;
          }
        }
      if (lane == 0) *cnt = 0;  // self-reset; the next launch is stream-ordered
    }
  };
  if (m.w >= 0) arrive(m.w, s, c0.x);  // head: s owns its first row, which started in segment m.w
  if (m.x >= 0) arrive(m.y, m.z, m.x);  // tail
}

// ATOMIC ablation: zero each carried row once (by the first segment of its tail run) before the atomic
// kernel. One warp per segment; most segments return after one meta load.
__global__ void merge_zero_carried(int S, int N, const int4* __restrict__ meta, float* __restrict__ C) {
  const int s = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (s >= S) return;
  const int4 m = meta[s];
  if (m.x < 0 || m.y != s) return;
  float* row = C + size_t(m.x) * N;
  for (int col = threadIdx.x % 32; col < N; col += 32) row[col] = 0.0f;
}

using MergeFn = void (*)(int, int, int, const int*, const int*, const float*, const float*, float*, const int2*,
                         float*, const int4*, int*);

template <int CF, int RPB, int SUB>
MergeFn pick_merge_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, SUB>;
    case 2: return &merge_spmm<CF, RPB, 2, true, SUB>;
    case 4:
      if constexpr (SUB == 32 && CF != 8) return &merge_spmm<CF, RPB, 4, true, 32>;
      else return nullptr;
    default: return nullptr;
  }
}

// RPB (warps per block) 1 / 2 / 4 / 8 / 16 for one (CF, SUB).
template <int CF, int SUB>
MergeFn pick_merge_rpb(int rpb, int vec) {
  switch (rpb) {
    case 1: return pick_merge_vec<CF, 1, SUB>(vec);
    case 2: return pick_merge_vec<CF, 2, SUB>(vec);
    case 4: return pick_merge_vec<CF, 4, SUB>(vec);
    case 8: return pick_merge_vec<CF, 8, SUB>(vec);
    case 16: return pick_merge_vec<CF, 16, SUB>(vec);
    default: return nullptr;
  }
}

template <int SUB>
MergeFn pick_merge_sub(int cf, int rpb, int vec) {
  switch (cf) {
    case 1: return pick_merge_rpb<1, SUB>(rpb, vec);
    case 2: return pick_merge_rpb<2, SUB>(rpb, vec);
    case 4: return SUB == 32 ? pick_merge_rpb<4, 32>(rpb, vec) : nullptr;
    case 8: return SUB == 32 ? pick_merge_rpb<8, 32>(rpb, vec) : nullptr;
    default: return nullptr;
  }
}

// Instantiated: SUB 32 with CF 1 / 2 / 4 and VEC 1 / 2 / 4, plus CF 8 with VEC 1 / 2; SUB 16 / 8 with
// CF 1 / 2 and VEC 1 / 2; RPB (warps per block) 1 / 2 / 4 / 8 / 16 for all; read-only loads.
inline MergeFn pick_merge(int cf, int rpb, int vec, int sub = 32) {
  switch (sub) {
    case 32: return pick_merge_sub<32>(cf, rpb, vec);
    case 16: return pick_merge_sub<16>(cf, rpb, vec);
    case 8: return pick_merge_sub<8>(cf, rpb, vec);
    default: return nullptr;
  }
}

// ATOMIC kernels (non-deterministic ablation): CF 1 / 2 x RPB 2 / 4 x VEC 1 / 2 / 4 at SUB 32, VEC 1 / 2 at
// SUB 16 / 8 (28 kernels); nullptr elsewhere.
template <int CF, int RPB, int SUB>
MergeFn pick_merge_atomic_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, SUB, true>;
    case 2: return &merge_spmm<CF, RPB, 2, true, SUB, true>;
    case 4:
      if constexpr (SUB == 32) return &merge_spmm<CF, RPB, 4, true, 32, true>;
      else return nullptr;
    default: return nullptr;
  }
}

template <int CF, int SUB>
MergeFn pick_merge_atomic_rpb(int rpb, int vec) {
  switch (rpb) {
    case 2: return pick_merge_atomic_vec<CF, 2, SUB>(vec);
    case 4: return pick_merge_atomic_vec<CF, 4, SUB>(vec);
    default: return nullptr;
  }
}

template <int SUB>
MergeFn pick_merge_atomic_sub(int cf, int rpb, int vec) {
  switch (cf) {
    case 1: return pick_merge_atomic_rpb<1, SUB>(rpb, vec);
    case 2: return pick_merge_atomic_rpb<2, SUB>(rpb, vec);
    default: return nullptr;
  }
}

inline MergeFn pick_merge_atomic(int cf, int rpb, int vec, int sub = 32) {
  switch (sub) {
    case 32: return pick_merge_atomic_sub<32>(cf, rpb, vec);
    case 16: return pick_merge_atomic_sub<16>(cf, rpb, vec);
    case 8: return pick_merge_atomic_sub<8>(cf, rpb, vec);
    default: return nullptr;
  }
}

}  // namespace kernels

// The SpMM kernel a merge config launches, for cudaFuncGetAttributes / occupancy queries (bench_gpu).
inline const void* merge_kernel_ptr(const KernelConfig& c) {
  return reinterpret_cast<const void*>(c.matomic ? kernels::pick_merge_atomic(c.cf, c.rpb, c.vec, c.sub)
                                                 : kernels::pick_merge(c.cf, c.rpb, c.vec, c.sub));
}

// Default cap on one plan's device memory (carry + counters + metadata + coordinates).
constexpr size_t kMergeCarryBudget = size_t(512) << 20;

// Per-matrix state of the merge-path kernel: segment boundaries, the carry buffer, per-segment run
// metadata and the arrival counters. The memory budget (build's budget_bytes) applies per plan: items per
// segment is raised until the plan fits, so a caller holding several plans spends one budget on each.
class MergePlan {
 public:
  MergePlan() = default;
  MergePlan(const MergePlan&) = delete;
  MergePlan& operator=(const MergePlan&) = delete;
  ~MergePlan() { release(); }

  // d_rowptr is the device CSR row pointer; items = rows + nonzeros per segment (per warp); max_n sizes
  // the carry buffer (segments x max_n floats). Returns the partition time in ms (preprocessing).
  float build(int M, int nnz, const int* d_rowptr, int items, int max_n, cudaStream_t stream = 0,
              size_t budget_bytes = kMergeCarryBudget) {
    release();
    M_ = M;
    requested_items_ = items;
    const long long L = (long long)M + nnz;
    items = merge_items_for_budget(L, items, max_n, budget_bytes);
    items_ = items;
    S_ = L == 0 ? 0 : int((L + items - 1) / items);
    if (items != requested_items_)
      std::fprintf(stderr, "merge plan: carry budget %zu MiB: items %d -> %d (%d segments, %zu MiB)\n",
                   budget_bytes >> 20, requested_items_, items, S_, (size_t(S_) * merge_bytes_per_segment(max_n)) >> 20);
    if (S_ == 0) return 0.0f;
    cudaMalloc(&coord_, sizeof(int2) * size_t(S_ + 1));
    cudaMalloc(&carry_, sizeof(float) * size_t(S_) * size_t(max_n));
    cudaMalloc(&meta_, sizeof(int4) * size_t(S_));
    cudaMalloc(&counters_, sizeof(int) * size_t(S_) * size_t((max_n + 7) / 8));  // narrowest column block: 8
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    kernels::merge_partition<<<(S_ + 1 + 255) / 256, 256, 0, stream>>>(S_, M, nnz, d_rowptr, coord_);
    kernels::merge_meta<<<(S_ + 255) / 256, 256, 0, stream>>>(S_, M, nnz, d_rowptr, coord_, meta_);
    cudaMemsetAsync(counters_, 0, sizeof(int) * size_t(S_) * size_t((max_n + 7) / 8), stream);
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
  int items() const { return items_; }  // effective (after the budget)
  int requested_items() const { return requested_items_; }
  int max_n() const { return max_n_; }

  // Enqueues the SpMM (fix-up fused in). The caller checks config_valid(cfg, N) and N <= max_n(). Launches
  // of one plan must not overlap (shared carry buffer and counters).
  void launch(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val, const float* B,
              float* C, cudaStream_t stream = 0) const {
    if (S_ == 0 || N == 0) return;
    kernels::MergeFn fn = cfg.matomic ? kernels::pick_merge_atomic(cfg.cf, cfg.rpb, cfg.vec, cfg.sub)
                                      : kernels::pick_merge(cfg.cf, cfg.rpb, cfg.vec, cfg.sub);
    if (cfg.matomic)  // zero only the carried rows, then add into C (non-deterministic ablation)
      kernels::merge_zero_carried<<<(S_ + 7) / 8, 256, 0, stream>>>(S_, N, meta_, C);
    const int cols = cfg.sub * cfg.cf * cfg.vec, per_block = cfg.rpb * (32 / cfg.sub);  // segments per block
    fn<<<dim3((S_ + per_block - 1) / per_block, (N + cols - 1) / cols), dim3(32, cfg.rpb), 0, stream>>>(
        S_, M_, N, rowptr, colind, val, B, C, coord_, carry_, meta_, counters_);
  }

 private:
  void release() {
    for (void* p : {static_cast<void*>(coord_), static_cast<void*>(carry_), static_cast<void*>(meta_),
                    static_cast<void*>(counters_)})
      if (p) cudaFree(p);
    coord_ = nullptr;
    carry_ = nullptr;
    meta_ = nullptr;
    counters_ = nullptr;
    S_ = 0;
  }
  int M_ = 0, S_ = 0, items_ = 0, requested_items_ = 0, max_n_ = 0;
  int2* coord_ = nullptr;
  float* carry_ = nullptr;
  int4* meta_ = nullptr;
  int* counters_ = nullptr;
};

}  // namespace gespmm
