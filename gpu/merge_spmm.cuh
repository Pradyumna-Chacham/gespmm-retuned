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
#include <type_traits>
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
// MODE: 0 = fused fix-up (default, deterministic), 1 = atomic ablation (non-deterministic), 2 = two-kernel
// fix-up: stops after the carry flush, merge_fixup_runs adds the carries (bit-identical to MODE 0).
// TRACE (MODE 0 only): lane 0 of every segment group in column block 0 records a TraceRec in g_trace[s]
// (t0, t1, first row, items, SM, ns spent from the first arrive to the end).
// PIPE (O2, MODE 0 / SUB 32 only; 0 = off): bit 0 prefetches the next chunk's colind / val, bit 1 issues B loads in
// batches ahead of the row-boundary loop. Bit-identical to PIPE 0.
// T (O5): element type of B and C, float or __half / __nv_bfloat16 (MODE 0, PIPE 0, no TRACE). A's values, the sums
// and `carry` stay fp32. The owner of a carried row writes its part to an fp32 second buffer, hcarry =
// carry + S * N (the plan allocates 2 * S * max_n floats), instead of to C, so C is rounded once, from the
// finished sum: the output is round_T of the fp32 kernel's output on the same B.
template <int CF, int RPB, int VEC, bool LDG, int SUB = 32, int MODE = 0, bool TRACE = false, int PIPE = 0,
          typename T = float>
__global__ void __launch_bounds__(32 * RPB)
merge_spmm(int S, int M, int N, const int* __restrict__ rowptr, const int* __restrict__ colind,
           const float* __restrict__ val, const T* __restrict__ B, T* __restrict__ C,
           const int2* __restrict__ coord, float* __restrict__ carry, const int4* __restrict__ meta,
           int* __restrict__ counters) {
  static_assert(SUB == 32 || SUB == 16 || SUB == 8, "SUB must be 32, 16 or 8");
  static_assert(MODE >= 0 && MODE <= 2, "MODE must be 0, 1 or 2");
  static_assert(!TRACE || MODE == 0, "TRACE is for the fused kernel only");
  static_assert(PIPE >= 0 && PIPE <= 3, "PIPE must be 0..3");
  static_assert(PIPE == 0 || (MODE == 0 && SUB == 32 && !TRACE), "PIPE needs the fused full-warp kernel");
  constexpr bool kLowp = !std::is_same_v<T, float>;
  static_assert(!kLowp || (MODE == 0 && PIPE == 0 && !TRACE), "low precision: fused MODE 0 only, no PIPE / TRACE");
  using VF = typename VecT<VEC>::type;      // carry traffic (fp32)
  using VT = typename VecTT<T, VEC>::type;  // B loads and C stores
  using V = VT;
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
  unsigned long long t0 = 0;
  if constexpr (TRACE) t0 = global_ns();
  const int col0 = blockIdx.y * kCols + lane * VEC;
  const bool full = (blockIdx.y + 1) * kCols <= N;
  const int2 c0 = coord[s], c1 = coord[s + 1];
  const int4 m = meta[s];  // {tail row, tail first, tail owner, head first}

  float acc[CF * VEC];
#pragma unroll
  for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  auto flush = [&](T* row) {  // C: row points at this lane's first column; resets the sums
#pragma unroll
    for (int c = 0; c < CF; ++c)
      if (full || col0 + SUB * VEC * c < N) store_vec(row + SUB * VEC * c, acc + c * VEC, static_cast<VT*>(nullptr));
#pragma unroll
    for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  };
  auto flush_carry = [&](float* row) {  // carry / hcarry (fp32 whatever T is); resets the sums
#pragma unroll
    for (int c = 0; c < CF; ++c)
      if (full || col0 + SUB * VEC * c < N) store_vec(row + SUB * VEC * c, acc + c * VEC, static_cast<VF*>(nullptr));
#pragma unroll
    for (int i = 0; i < CF * VEC; ++i) acc[i] = 0.0f;
  };
  [[maybe_unused]] float* const hcarry = carry + size_t(S) * N;  // lowp only: the owners' parts of carried rows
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
    if constexpr (MODE == 1) {
      if (row == c0.x && m.w >= 0) {
        flush_atomic(reinterpret_cast<float*>(C) + size_t(row) * N + col0);  // MODE 1 is fp32 only
        return;
      }
    }
    if constexpr (kLowp) {
      if (row == c0.x && m.w >= 0) {  // the owner's part of a carried row: fp32, rounded once by arrive
        flush_carry(hcarry + size_t(s) * N + col0);
        return;
      }
    }
    flush(C + size_t(row) * N + col0);
  };

  int r = c0.x;  // current row (uniform across the group)
  int row_end = r < M ? load<LDG>(rowptr + r + 1) : INT_MAX;
  [[maybe_unused]] constexpr int kBatch = (32 / (CF * VEC)) < 2 ? 2 : (32 / (CF * VEC)) > 8 ? 8 : 32 / (CF * VEC);
  // O2 bit 0: the next chunk's nonzeros, loaded while the current chunk is consumed.
  [[maybe_unused]] int nxt_col = 0;
  [[maybe_unused]] float nxt_val = 0.0f;
  if constexpr (PIPE & 1) {
    if (lane < min(SUB, c1.y - c0.y)) {
      nxt_col = load<LDG>(colind + c0.y + lane);
      nxt_val = load<LDG>(val + c0.y + lane);
    }
  }
  for (int base = c0.y; base < c1.y; base += SUB) {
    const int cnt = min(SUB, c1.y - base);
    int my_col = 0;
    float my_val = 0.0f;
    if constexpr (PIPE & 1) {
      my_col = nxt_col;  // this chunk, loaded one iteration ago
      my_val = nxt_val;
      nxt_col = 0;
      nxt_val = 0.0f;
      if (lane < min(SUB, c1.y - (base + SUB))) {  // the next chunk (bounds-checked against the segment end)
        nxt_col = load<LDG>(colind + base + SUB + lane);
        nxt_val = load<LDG>(val + base + SUB + lane);
      }
    } else {
    if (lane < cnt) {  // one coalesced load of up to SUB nonzeros
      my_col = load<LDG>(colind + base + lane);
      my_val = load<LDG>(val + base + lane);
    }
    }
    if constexpr (PIPE & 2) {
      for (int k = 0; k < cnt; k += kBatch) {
        int jj[kBatch];
        float av[kBatch];
        V bq[kBatch][CF];
#pragma unroll
        for (int u = 0; u < kBatch; ++u) {  // every lane of the group takes part in every shuffle
          const int ks = min(k + u, cnt - 1);
          jj[u] = __shfl_sync(mask, my_col, ks, SUB);
          av[u] = __shfl_sync(mask, my_val, ks, SUB);
          if (k + u < cnt) {
            const T* b = B + size_t(jj[u]) * N + col0;
#pragma unroll
            for (int c = 0; c < CF; ++c)
              if (full || col0 + SUB * VEC * c < N) bq[u][c] = load<LDG>(reinterpret_cast<const V*>(b + SUB * VEC * c));
          }
        }
#pragma unroll
        for (int u = 0; u < kBatch; ++u) {
          if (k + u < cnt) {
            const int p = base + k + u;
            while (r < c1.x && row_end <= p) {  // rows that end before nonzero p, empty rows included
              flush_row(r);
              ++r;
              row_end = r < M ? load<LDG>(rowptr + r + 1) : INT_MAX;
            }
#pragma unroll
            for (int c = 0; c < CF; ++c)
              if (full || col0 + SUB * VEC * c < N) fma_vec(acc + c * VEC, av[u], bq[u][c]);
          }
        }
      }
    } else
    for (int k = 0; k < cnt; ++k) {
      const int p = base + k;
      while (r < c1.x && row_end <= p) {  // rows that end before nonzero p, empty rows included
        flush_row(r);
        ++r;
        row_end = r < M ? load<LDG>(rowptr + r + 1) : INT_MAX;
      }
      const int j = __shfl_sync(mask, my_col, k, SUB);
      const float a = __shfl_sync(mask, my_val, k, SUB);
      const T* b = B + size_t(j) * N + col0;
#pragma unroll
      for (int c = 0; c < CF; ++c)
        if (full || col0 + SUB * VEC * c < N) fma_vec(acc + c * VEC, a, load<LDG>(reinterpret_cast<const VT*>(b + SUB * VEC * c)));
    }
  }
  while (r < c1.x) {  // rows that end after the segment's last nonzero (and empty rows)
    flush_row(r);
    ++r;
  }
  if constexpr (MODE == 1) {
    if (m.x >= 0) flush_atomic(reinterpret_cast<float*>(C) + size_t(m.x) * N + col0);  // the unfinished last row: added, no carry
    return;  // no arrive calls
  }
  if (m.x >= 0) flush_carry(carry + size_t(s) * N + col0);  // the unfinished last row (tail run)
  if constexpr (MODE == 2) return;  // merge_fixup_runs adds the carries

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
      // VEC-wide loads and stores, like flush (D-170: the scalar per-v loop used 1/VEC of each sector).
      // Per column the arithmetic is unchanged: sum = 0, sum += carry[t] in segment order, C = C + sum
      // (1.0f * x is exact), so the output stays bit-identical to merge_fixup_runs.
#pragma unroll
      for (int c = 0; c < CF; ++c)
        if (full || col0 + SUB * VEC * c < N) {  // N % VEC == 0, so a VEC group is all in or all out
          float sum[VEC];
#pragma unroll
          for (int v = 0; v < VEC; ++v) sum[v] = 0.0f;
          for (int t = first; t < owner; ++t)
            fma_vec(sum, 1.0f, __ldcg(reinterpret_cast<const VF*>(carry + size_t(t) * N + col0 + SUB * VEC * c)));
          T* cr = C + size_t(row) * N + col0 + SUB * VEC * c;
          if constexpr (kLowp)  // the owner's part is in hcarry (fp32), not in C: one rounding, at the store
            fma_vec(sum, 1.0f, __ldcg(reinterpret_cast<const VF*>(hcarry + size_t(owner) * N + col0 + SUB * VEC * c)));
          else
            fma_vec(sum, 1.0f, __ldcg(reinterpret_cast<const VF*>(cr)));
          store_vec(cr, sum, static_cast<VT*>(nullptr));
        }
      if (lane == 0) *cnt = 0;  // self-reset; the next launch is stream-ordered
    }
  };
  unsigned long long t_before = 0;
  if constexpr (TRACE) t_before = global_ns();
  if (m.w >= 0) arrive(m.w, s, c0.x);  // head: s owns its first row, which started in segment m.w
  if (m.x >= 0) arrive(m.y, m.z, m.x);  // tail
  if constexpr (TRACE) {
    if (lane == 0 && blockIdx.y == 0 && g_trace) {
      const unsigned long long t1 = global_ns();
      const unsigned long long fix = (m.w >= 0 || m.x >= 0) ? t1 - t_before : 0ull;
      g_trace[s] = TraceRec{t0, t1, c0.x, c1.y - c0.y, sm_id(), int(fix > (unsigned long long)INT_MAX ? (unsigned long long)INT_MAX : fix)};
    }
  }
}

// Two-kernel fix-up (MODE 2): block (s, column chunk) returns unless s is the first segment of a carried
// run; then C[r][col] += carries of segments s .. owner-1, summed in segment order from 0 (the same
// arithmetic as the fused finisher, so the output is bit-identical to MODE 0).
__global__ void merge_fixup_runs(int S, int N, const int4* __restrict__ meta, const float* __restrict__ carry,
                                 float* __restrict__ C) {
  const int s = blockIdx.x;
  if (s >= S) return;
  const int4 m = meta[s];
  if (!(m.x >= 0 && m.y == s)) return;
  const int col = blockIdx.y * 128 + threadIdx.x;
  if (col >= N) return;
  float sum = 0.0f;
  for (int t = s; t < m.z; ++t) sum += carry[size_t(t) * N + col];
  float* cr = C + size_t(m.x) * N + col;
  *cr = *cr + sum;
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

template <typename T>
using MergeFnT = void (*)(int, int, int, const int*, const int*, const float*, const T*, T*, const int2*, float*,
                          const int4*, int*);
using MergeFn = MergeFnT<float>;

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

// Low-precision fused kernels (O5; T = __half or __nv_bfloat16): the same (CF, RPB, VEC, SUB) set as pick_merge, MODE 0,
// PIPE 0, no TRACE, read-only loads: 95 kernels per type.
template <typename T, int CF, int RPB, int SUB>
MergeFnT<T> pick_merge_lp_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, SUB, 0, false, 0, T>;
    case 2: return &merge_spmm<CF, RPB, 2, true, SUB, 0, false, 0, T>;
    case 4:
      if constexpr (SUB == 32 && CF != 8) return &merge_spmm<CF, RPB, 4, true, 32, 0, false, 0, T>;
      else return nullptr;
    default: return nullptr;
  }
}
template <typename T, int CF, int SUB>
MergeFnT<T> pick_merge_lp_rpb(int rpb, int vec) {
  switch (rpb) {
    case 1: return pick_merge_lp_vec<T, CF, 1, SUB>(vec);
    case 2: return pick_merge_lp_vec<T, CF, 2, SUB>(vec);
    case 4: return pick_merge_lp_vec<T, CF, 4, SUB>(vec);
    case 8: return pick_merge_lp_vec<T, CF, 8, SUB>(vec);
    case 16: return pick_merge_lp_vec<T, CF, 16, SUB>(vec);
    default: return nullptr;
  }
}
template <typename T, int SUB>
MergeFnT<T> pick_merge_lp_sub(int cf, int rpb, int vec) {
  switch (cf) {
    case 1: return pick_merge_lp_rpb<T, 1, SUB>(rpb, vec);
    case 2: return pick_merge_lp_rpb<T, 2, SUB>(rpb, vec);
    case 4: return SUB == 32 ? pick_merge_lp_rpb<T, 4, 32>(rpb, vec) : nullptr;
    case 8: return SUB == 32 ? pick_merge_lp_rpb<T, 8, 32>(rpb, vec) : nullptr;
    default: return nullptr;
  }
}
template <typename T>
MergeFnT<T> pick_merge_lp(int cf, int rpb, int vec, int sub = 32) {
  switch (sub) {
    case 32: return pick_merge_lp_sub<T, 32>(cf, rpb, vec);
    case 16: return pick_merge_lp_sub<T, 16>(cf, rpb, vec);
    case 8: return pick_merge_lp_sub<T, 8>(cf, rpb, vec);
    default: return nullptr;
  }
}

// ATOMIC kernels (non-deterministic ablation): CF 1 / 2 x RPB 2 / 4 x VEC 1 / 2 / 4 at SUB 32, VEC 1 / 2 at
// SUB 16 / 8 (28 kernels); nullptr elsewhere.
template <int CF, int RPB, int SUB, int MODE>
MergeFn pick_merge_atomic_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, SUB, MODE>;
    case 2: return &merge_spmm<CF, RPB, 2, true, SUB, MODE>;
    case 4:
      if constexpr (SUB == 32) return &merge_spmm<CF, RPB, 4, true, 32, MODE>;
      else return nullptr;
    default: return nullptr;
  }
}

template <int CF, int SUB, int MODE>
MergeFn pick_merge_atomic_rpb(int rpb, int vec) {
  switch (rpb) {
    case 2: return pick_merge_atomic_vec<CF, 2, SUB, MODE>(vec);
    case 4: return pick_merge_atomic_vec<CF, 4, SUB, MODE>(vec);
    default: return nullptr;
  }
}

template <int SUB, int MODE>
MergeFn pick_merge_atomic_sub(int cf, int rpb, int vec) {
  switch (cf) {
    case 1: return pick_merge_atomic_rpb<1, SUB, MODE>(rpb, vec);
    case 2: return pick_merge_atomic_rpb<2, SUB, MODE>(rpb, vec);
    default: return nullptr;
  }
}

template <int MODE>
MergeFn pick_merge_mode(int cf, int rpb, int vec, int sub) {
  switch (sub) {
    case 32: return pick_merge_atomic_sub<32, MODE>(cf, rpb, vec);
    case 16: return pick_merge_atomic_sub<16, MODE>(cf, rpb, vec);
    case 8: return pick_merge_atomic_sub<8, MODE>(cf, rpb, vec);
    default: return nullptr;
  }
}
inline MergeFn pick_merge_atomic(int cf, int rpb, int vec, int sub = 32) { return pick_merge_mode<1>(cf, rpb, vec, sub); }
// Two-kernel fix-up (MODE 2): the same 28 kernels as the atomic set.
inline MergeFn pick_merge_fix(int cf, int rpb, int vec, int sub = 32) { return pick_merge_mode<2>(cf, rpb, vec, sub); }

// Traced fused kernels (MODE 0, SUB 32): CF 1 / 2 x RPB 2 / 4 x VEC 1 / 2 / 4 (12 kernels); nullptr elsewhere.
template <int CF, int RPB>
MergeFn pick_merge_traced_vec(int vec) {
  switch (vec) {
    case 1: return &merge_spmm<CF, RPB, 1, true, 32, 0, true>;
    case 2: return &merge_spmm<CF, RPB, 2, true, 32, 0, true>;
    case 4: return &merge_spmm<CF, RPB, 4, true, 32, 0, true>;
    default: return nullptr;
  }
}
template <int CF>
MergeFn pick_merge_traced_rpb(int rpb, int vec) {
  switch (rpb) {
    case 2: return pick_merge_traced_vec<CF, 2>(vec);
    case 4: return pick_merge_traced_vec<CF, 4>(vec);
    default: return nullptr;
  }
}
inline MergeFn pick_merge_traced(int cf, int rpb, int vec, int sub = 32) {
  if (sub != 32) return nullptr;
  switch (cf) {
    case 1: return pick_merge_traced_rpb<1>(rpb, vec);
    case 2: return pick_merge_traced_rpb<2>(rpb, vec);
    default: return nullptr;
  }
}

// O2 software-pipelined instantiations: fused MODE 0, SUB 32, CF 1/2/4, RPB 1/2/4/8, VEC 1/2/4, PIPE 1/2/3 (108 kernels).
template <int CF, int RPB, int VEC>
MergeFn pick_merge_pipe_p(int pipe) {
  switch (pipe) {
    case 1: return &merge_spmm<CF, RPB, VEC, true, 32, 0, false, 1>;
    case 2: return &merge_spmm<CF, RPB, VEC, true, 32, 0, false, 2>;
    case 3: return &merge_spmm<CF, RPB, VEC, true, 32, 0, false, 3>;
  }
  return nullptr;
}
template <int CF, int RPB>
MergeFn pick_merge_pipe_vec(int vec, int pipe) {
  switch (vec) {
    case 1: return pick_merge_pipe_p<CF, RPB, 1>(pipe);
    case 2: return pick_merge_pipe_p<CF, RPB, 2>(pipe);
    case 4: return pick_merge_pipe_p<CF, RPB, 4>(pipe);
  }
  return nullptr;
}
template <int CF>
MergeFn pick_merge_pipe_rpb(int rpb, int vec, int pipe) {
  switch (rpb) {
    case 1: return pick_merge_pipe_vec<CF, 1>(vec, pipe);
    case 2: return pick_merge_pipe_vec<CF, 2>(vec, pipe);
    case 4: return pick_merge_pipe_vec<CF, 4>(vec, pipe);
    case 8: return pick_merge_pipe_vec<CF, 8>(vec, pipe);
  }
  return nullptr;
}
inline MergeFn pick_merge_pipe(int cf, int rpb, int vec, int pipe) {
  switch (cf) {
    case 1: return pick_merge_pipe_rpb<1>(rpb, vec, pipe);
    case 2: return pick_merge_pipe_rpb<2>(rpb, vec, pipe);
    case 4: return pick_merge_pipe_rpb<4>(rpb, vec, pipe);
  }
  return nullptr;
}

}  // namespace kernels

// The SpMM kernel a merge config launches, for cudaFuncGetAttributes / occupancy queries (bench_gpu).
inline const void* merge_kernel_ptr(const KernelConfig& c) {
  if (c.half) return reinterpret_cast<const void*>(kernels::pick_merge_lp<__half>(c.cf, c.rpb, c.vec, c.sub));
  if (c.bf16) return reinterpret_cast<const void*>(kernels::pick_merge_lp<__nv_bfloat16>(c.cf, c.rpb, c.vec, c.sub));
  if (c.pipe != 0) return reinterpret_cast<const void*>(kernels::pick_merge_pipe(c.cf, c.rpb, c.vec, c.pipe));
  return reinterpret_cast<const void*>(c.matomic ? kernels::pick_merge_atomic(c.cf, c.rpb, c.vec, c.sub)
                                        : c.mfix ? kernels::pick_merge_fix(c.cf, c.rpb, c.vec, c.sub)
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
  // lowp (O5): the plan serves fp16 / bf16 features (launch_lp): the carry buffer holds 2 * S * max_n floats
  // (carry, then hcarry) and the budget counts both.
  float build(int M, int nnz, const int* d_rowptr, int items, int max_n, cudaStream_t stream = 0,
              size_t budget_bytes = kMergeCarryBudget, bool lowp = false) {
    release();
    lowp_ = lowp;
    M_ = M;
    max_n_ = max_n;  // set before the empty-matrix return, so callers see the width they asked for
    requested_items_ = items;
    const long long L = (long long)M + nnz;
    items = merge_items_for_budget(L, items, max_n, budget_bytes, lowp);
    items_ = items;
    S_ = L == 0 ? 0 : int((L + items - 1) / items);
    if (items != requested_items_)
      std::fprintf(stderr, "merge plan: carry budget %zu MiB: items %d -> %d (%d segments, %zu MiB)\n",
                   budget_bytes >> 20, requested_items_, items, S_, (size_t(S_) * merge_bytes_per_segment(max_n, lowp)) >> 20);
    if (S_ == 0) return 0.0f;
    // A failed allocation releases the plan (segments 0) and returns -1; cudaGetLastError then reports it.
    if (cudaMalloc(&coord_, sizeof(int2) * size_t(S_ + 1)) != cudaSuccess ||
        cudaMalloc(&carry_, sizeof(float) * size_t(lowp ? 2 : 1) * size_t(S_) * size_t(max_n)) != cudaSuccess ||
        cudaMalloc(&meta_, sizeof(int4) * size_t(S_)) != cudaSuccess ||
        cudaMalloc(&counters_, sizeof(int) * size_t(S_) * size_t((max_n + 7) / 8)) != cudaSuccess) {  // narrowest column block: 8
      release();
      return -1.0f;
    }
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
    return ms;
  }
  int rows() const { return M_; }
  int segments() const { return S_; }
  int items() const { return items_; }  // effective (after the budget)
  int requested_items() const { return requested_items_; }
  int max_n() const { return max_n_; }
  bool lowp() const { return lowp_; }

  // Enqueues the SpMM (fix-up fused in; cfg.mfix: a second kernel adds the carries). The caller checks
  // config_valid(cfg, N) and N <= max_n(). Launches of one plan must not overlap (shared carry buffer and
  // counters). traced: the fused kernel that records one TraceRec per segment into g_trace (only configs
  // pick_merge_traced covers; not with matomic / mfix).
  void launch(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val, const float* B,
              float* C, cudaStream_t stream = 0, bool traced = false) const {
    if (S_ == 0 || N == 0) return;
    kernels::MergeFn fn = traced       ? kernels::pick_merge_traced(cfg.cf, cfg.rpb, cfg.vec, cfg.sub)
                          : cfg.pipe != 0 ? kernels::pick_merge_pipe(cfg.cf, cfg.rpb, cfg.vec, cfg.pipe)
                          : cfg.matomic ? kernels::pick_merge_atomic(cfg.cf, cfg.rpb, cfg.vec, cfg.sub)
                          : cfg.mfix    ? kernels::pick_merge_fix(cfg.cf, cfg.rpb, cfg.vec, cfg.sub)
                                        : kernels::pick_merge(cfg.cf, cfg.rpb, cfg.vec, cfg.sub);
    if (cfg.matomic)  // zero only the carried rows, then add into C (non-deterministic ablation)
      kernels::merge_zero_carried<<<(S_ + 7) / 8, 256, 0, stream>>>(S_, N, meta_, C);
    const int cols = cfg.sub * cfg.cf * cfg.vec, per_block = cfg.rpb * (32 / cfg.sub);  // segments per block
    fn<<<dim3((S_ + per_block - 1) / per_block, (N + cols - 1) / cols), dim3(32, cfg.rpb), 0, stream>>>(
        S_, M_, N, rowptr, colind, val, B, C, coord_, carry_, meta_, counters_);
    if (cfg.mfix) kernels::merge_fixup_runs<<<dim3(S_, (N + 127) / 128), 128, 0, stream>>>(S_, N, meta_, carry_, C);
  }

  // Low-precision SpMM (O5): B and C as T = __half / __nv_bfloat16 (cfg.half / cfg.bf16 must match T), fused MODE 0.
  // The caller checks config_valid(cfg, N) and N <= max_n(). Returns cudaErrorInvalidValue, launching nothing, if
  // the plan is not lowp, cfg is matomic / mfix / piped, the precision flag does not match T, or no kernel exists;
  // cudaSuccess for an empty plan or N == 0; otherwise the launch's cudaGetLastError().
  template <typename T>
  cudaError_t launch_lp(const KernelConfig& cfg, int N, const int* rowptr, const int* colind, const float* val,
                        const T* B, T* C, cudaStream_t stream = 0) const {
    static_assert(std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>, "T must be __half or __nv_bfloat16");
    constexpr bool kHalf = std::is_same_v<T, __half>;
    if (!lowp_ || cfg.matomic || cfg.mfix || cfg.pipe != 0 || (kHalf ? (!cfg.half || cfg.bf16) : (!cfg.bf16 || cfg.half)))
      return cudaErrorInvalidValue;
    const kernels::MergeFnT<T> fn = kernels::pick_merge_lp<T>(cfg.cf, cfg.rpb, cfg.vec, cfg.sub);
    if (!fn) return cudaErrorInvalidValue;
    if (S_ == 0 || N == 0) return cudaSuccess;
    const int cols = cfg.sub * cfg.cf * cfg.vec, per_block = cfg.rpb * (32 / cfg.sub);  // segments per block
    fn<<<dim3((S_ + per_block - 1) / per_block, (N + cols - 1) / cols), dim3(32, cfg.rpb), 0, stream>>>(
        S_, M_, N, rowptr, colind, val, B, C, coord_, carry_, meta_, counters_);
    return cudaGetLastError();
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
  bool lowp_ = false;
  int2* coord_ = nullptr;
  float* carry_ = nullptr;
  int4* meta_ = nullptr;
  int* counters_ = nullptr;
};

}  // namespace gespmm
