// Merge-path partitioning (include/merge_path.hpp, D-159): on matrices with empty rows, one giant row,
// no nonzeros and a single row, cutting the work list into S segments must (1) visit every nonzero
// exactly once, (2) give every row exactly one owner segment, (3) give every segment the same number
// of work items to within one, and (4) leave at most one carry per segment, for a row its owner comes after.
#include <cstdio>
#include <vector>

#include "check.hpp"
#include "csr.hpp"
#include "merge_path.hpp"
#include "rng.hpp"

using namespace gespmm;

static std::vector<int> rowptr_from(const std::vector<int>& len) {
  std::vector<int> rp(len.size() + 1, 0);
  for (size_t i = 0; i < len.size(); ++i) rp[i + 1] = rp[i] + len[i];
  return rp;
}

static int checked = 0;

static void check_partition(const char* name, const std::vector<int>& rp, int S) {
  const int M = int(rp.size()) - 1, nnz = rp.back();
  std::vector<int> nz_seen(size_t(nnz), 0), owner(size_t(M), -1);
  long long prev_end = 0;
  bool ok = true;
  for (int s = 0; s < S; ++s) {
    const long long d0 = merge::segment_start(s, S, M, nnz), d1 = merge::segment_start(s + 1, S, M, nnz);
    ok &= d0 == prev_end;
    prev_end = d1;
    const long long L = (long long)M + nnz;
    ok &= d1 - d0 == L / S || d1 - d0 == L / S + 1;  // (3) balanced to within one item
    const merge::Coord c0 = merge::search(d0, rp.data(), M, nnz), c1 = merge::search(d1, rp.data(), M, nnz);
    ok &= c0.row + c0.nz == d0 && c1.row + c1.nz == d1;
    ok &= c0.row <= c1.row && c0.nz <= c1.nz;
    for (int r = c0.row; r < c1.row; ++r) {  // owned rows
      ok &= owner[size_t(r)] == -1;
      owner[size_t(r)] = s;
      for (int p = merge::owned_lo(r, c0, rp.data()); p < rp[size_t(r) + 1]; ++p) ++nz_seen[size_t(p)];
    }
    if (c1.row < M)  // the carry row: (4) its owner is a later segment (checked below)
      for (int p = merge::carry_lo(c0, c1, rp.data()); p < c1.nz; ++p) ++nz_seen[size_t(p)];
  }
  ok &= prev_end == (long long)M + nnz;
  for (int r = 0; r < M; ++r) ok &= owner[size_t(r)] >= 0;  // (2)
  for (int p = 0; p < nnz; ++p) ok &= nz_seen[size_t(p)] == 1;  // (1)
  CHECK(ok);
  if (!ok) std::fprintf(stderr, "  %s, %d segments: partition broken\n", name, S);
  ++checked;
}

int main() {
  SplitMix64 rng(11);
  std::vector<std::pair<const char*, std::vector<int>>> cases;
  cases.push_back({"empty rows only", std::vector<int>(50, 0)});
  cases.push_back({"single row", {1000}});
  cases.push_back({"single empty row", {0}});
  {
    std::vector<int> len(400);
    for (auto& l : len) l = int(rng.below(5));
    len[200] = 50000;
    cases.push_back({"one giant row", len});
  }
  {
    std::vector<int> len(1000);
    for (size_t i = 0; i < len.size(); ++i) len[i] = i % 7 == 0 ? 0 : int(rng.below(40));
    cases.push_back({"mixed with empty rows", len});
  }
  {
    std::vector<int> len(300, 16);
    cases.push_back({"regular", len});
  }
  for (auto& [name, len] : cases) {
    const std::vector<int> rp = rowptr_from(len);
    for (int S : {1, 2, 3, 7, 16, 64, 1000, 5000}) check_partition(name, rp, S);
  }
  // Exhaustive search check on a small matrix: search(d) equals a sequential walk of the work list.
  const std::vector<int> rp = rowptr_from({2, 0, 3, 0, 0, 1});
  const int M = 6, nnz = 6;
  int row = 0, nz = 0;
  for (int d = 0; d <= M + nnz; ++d) {
    const merge::Coord c = merge::search(d, rp.data(), M, nnz);
    CHECK(c.row == row && c.nz == nz);
    if (row < M && rp[size_t(row) + 1] <= nz) ++row;  // the next item finishes a row ...
    else ++nz;                                         // ... or consumes a nonzero
    ++checked;
  }
  std::printf("%d merge-path checks\n", checked);
  return test_exit();
}
