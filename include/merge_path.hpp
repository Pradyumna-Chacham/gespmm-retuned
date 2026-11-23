// Merge-path partitioning of CSR work (Phase 3, decision log D-159), shared by the GPU kernel
// (gpu/merge_spmm.cuh) and the CPU kernel (cpu/spmm_kernels.inc), so both run the same tested logic.
//
// A row-split kernel gives each worker whole rows, so one long row is one worker's problem. Merge
// path (Merrill & Garland, SC'16) instead splits the combined work list of a CSR matrix into equal
// pieces. That list merges two sorted sequences:
//   a = the row-end offsets rowptr[1..M]  (one "finish row i" item per row, empty rows included)
//   b = the nonzero indices 0..nnz-1      (one "multiply nonzero j" item per nonzero)
// in the order a sequential row-by-row loop consumes them. Its length is M + nnz, and any point on
// it is a coordinate (row, nz) with row + nz = position ("diagonal"). Cutting the list at equally
// spaced diagonals gives every worker the same number of items, however skewed the rows are.
//
// A segment [d0, d1) then contains:
//   - rows that END inside it (row index in [c0.row, c1.row)): their nonzeros from max(rowptr[row],
//     c0.nz) up to rowptr[row+1]. The segment that ends a row OWNS it and writes C[row] with "=".
//   - possibly one row that continues past it (row c1.row, nonzeros [max(rowptr[c1.row], c0.nz),
//     c1.nz)): a partial sum, written to the segment's CARRY slot.
// A fix-up then adds every carry into its row in segment order (deterministic: the same floating-point
// sum every run). A row spanning several segments gets one carry from each segment before its owner.
// The GPU kernel fuses the fix-up into the SpMM: the last of a carried row's participants (its carry
// producers and its owner) to finish does the sum, found with the helpers below (segment_of, tail_run,
// head_first).
#pragma once

#include <cstddef>

#if defined(__CUDACC__)
#define GESPMM_HD __host__ __device__ __forceinline__
#else
#define GESPMM_HD inline
#endif

namespace gespmm {
namespace merge {

struct Coord {
  int row;  // rows finished before this point
  int nz;   // nonzeros consumed before this point
};

// The merge-path coordinate at `diag` (0 <= diag <= M + nnz): the largest row count x such that
// every row before x ends at or before the nonzeros consumed by then. Binary search, O(log M).
// rowptr has M + 1 entries; row_end(i) = rowptr[i + 1].
GESPMM_HD Coord search(long long diag, const int* rowptr, int M, int nnz) {
  long long lo = diag > nnz ? diag - nnz : 0;
  long long hi = diag < M ? diag : M;
  while (lo < hi) {
    const long long mid = (lo + hi) >> 1;
    // Row `mid` finishes before nonzero (diag - mid - 1) is consumed iff its end offset is <= that
    // nonzero's index: then the split lies to the right of mid.
    if (rowptr[mid + 1] <= diag - mid - 1) lo = mid + 1;
    else hi = mid;
  }
  return Coord{int(lo), int(diag - lo)};
}

// Diagonal where segment s of `segments` equal pieces starts (segment s = [start(s), start(s+1))).
GESPMM_HD long long segment_start(int s, int segments, int M, int nnz) {
  const long long L = (long long)M + nnz;
  return L * s / segments;
}

// The two kinds of work in segment [c0, c1), as nonzero ranges. `owned` rows are [c0.row, c1.row);
// row r's range is [owned_lo(r), rowptr[r + 1]). The carry row is c1.row (when c1.row < M), with
// range [carry_lo, c1.nz); it has a carry only if that range is non-empty.
GESPMM_HD int owned_lo(int r, Coord c0, const int* rowptr) { return r == c0.row ? c0.nz : rowptr[r]; }
GESPMM_HD int carry_lo(Coord c0, Coord c1, const int* rowptr) {
  return c1.row == c0.row ? c0.nz : rowptr[c1.row];
}

// The segment containing work item d (0 <= d < M + nnz, S > 0): the largest s with segment_start(s) <= d.
// segment_start(s) = floor(L * s / S) <= d  <=>  L * s < (d + 1) * S.
GESPMM_HD int segment_of(long long d, int S, int M, int nnz) {
  const long long L = (long long)M + nnz;
  const long long s = ((d + 1) * S - 1) / L;
  return int(s < S - 1 ? s : S - 1);
}

// A row carried across segments: its carry producers are segments first .. owner-1, its owner is the
// segment that finishes it (writes its own part with "=").
struct Run {
  int row, first, owner;
};

// Row r's first nonzero is work item r + rowptr[r]; its "finish row r" item is r + rowptr[r + 1].
// The run of segment [c0, c1)'s carry row, or {-1, -1, -1} if the segment has no carry.
GESPMM_HD Run tail_run(Coord c0, Coord c1, const int* rowptr, int S, int M, int nnz) {
  if (c1.row < M && carry_lo(c0, c1, rowptr) < c1.nz) {
    const int r = c1.row;
    return Run{r, segment_of((long long)r + rowptr[r], S, M, nnz), segment_of((long long)r + rowptr[r + 1], S, M, nnz)};
  }
  return Run{-1, -1, -1};
}

// If segment s owns its first row r = c0.row and that row started in an earlier segment: the first
// segment of r's run (s is its owner). Otherwise -1 (an empty row starts and ends in s).
GESPMM_HD int head_first(int s, Coord c0, Coord c1, const int* rowptr, int S, int M, int nnz) {
  if (c0.row < c1.row) {
    const int f = segment_of((long long)c0.row + rowptr[c0.row], S, M, nnz);
    return f < s ? f : -1;
  }
  return -1;
}

}  // namespace merge

// Device bytes per segment of a MergePlan: carry (4 * max_n), counters (4 * ceil(max_n / 8)), meta int4, coord int2.
// lowp (O5, fp16 / bf16 features): a second fp32 buffer of the same size (hcarry), so the carry term doubles.
inline size_t merge_bytes_per_segment(int max_n, bool lowp = false) {
  return size_t(lowp ? 8 : 4) * size_t(max_n) + size_t(4) * size_t((max_n + 7) / 8) + 16 + 8;
}

// Smallest items per segment >= `items` whose plan (S = ceil(L / items) segments) fits `budget_bytes`;
// `items` itself when it already fits or L == 0. CPU only.
inline int merge_items_for_budget(long long L, int items, int max_n, size_t budget_bytes, bool lowp = false) {
  if (L == 0) return items;
  const size_t seg = merge_bytes_per_segment(max_n, lowp);
  const long long s_max = budget_bytes / seg > 0 ? (long long)(budget_bytes / seg) : 1;
  if ((L + items - 1) / items <= s_max) return items;
  return int((L + s_max - 1) / s_max);
}

}  // namespace gespmm
