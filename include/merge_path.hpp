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
// A fix-up pass then adds every carry into its row in segment order (deterministic: the same
// floating-point sum every run). A row spanning several segments gets one carry from each segment
// before its owner.
#pragma once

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

}  // namespace merge
}  // namespace gespmm
