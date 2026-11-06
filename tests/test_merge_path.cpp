// Merge-path partitioning (include/merge_path.hpp, D-159): on matrices with empty rows, one giant row,
// no nonzeros and a single row, cutting the work list into S segments must (1) visit every nonzero
// exactly once, (2) give every row exactly one owner segment, (3) give every segment the same number
// of work items to within one, and (4) leave at most one carry per segment, for a row its owner comes after.
// The fused fix-up's helpers (segment_of, tail_run, head_first) must agree with those definitions.
#include <algorithm>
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

// segment_of(d) is the largest s with segment_start(s) <= d, for every work item d.
static void check_segment_of() {
  for (int M : {0, 1, 5, 40})
    for (int nnz : {0, 1, 7, 100})
      for (int S : {1, 2, 3, 7, 16, 64, 300}) {
        if (M + nnz == 0) continue;
        bool ok = true;
        for (long long d = 0; d < (long long)M + nnz; ++d) {
          int want = 0;
          while (want + 1 < S && merge::segment_start(want + 1, S, M, nnz) <= d) ++want;
          ok &= merge::segment_of(d, S, M, nnz) == want;
        }
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  segment_of wrong for M=%d nnz=%d S=%d\n", M, nnz, S);
        ++checked;
      }
}

// tail_run / head_first against the old definitions: carry_row[s] per segment, runs = maximal blocks
// of equal carry_row, owner = run end + 1 (which must finish that row).
// Only for S <= M + nnz (every segment has an item; MergePlan::build gives S = ceil((M + nnz) / items)):
// with empty segments a run is no longer a contiguous block of equal carry_row.
static void check_runs(const char* name, const std::vector<int>& rp, int S) {
  const int M = int(rp.size()) - 1, nnz = rp.back();
  if (S > M + nnz) return;
  std::vector<merge::Coord> c(size_t(S) + 1);
  for (int s = 0; s <= S; ++s) c[size_t(s)] = merge::search(merge::segment_start(s, S, M, nnz), rp.data(), M, nnz);
  std::vector<int> carry_row(size_t(S), -1);
  for (int s = 0; s < S; ++s) {
    const merge::Coord c0 = c[size_t(s)], c1 = c[size_t(s) + 1];
    if (c1.row < M && (c1.row == c0.row ? c0.nz : rp[size_t(c1.row)]) < c1.nz) carry_row[size_t(s)] = c1.row;
  }
  std::vector<int> run_first(size_t(S), -1), run_owner(size_t(S), -1);  // per segment with a carry
  bool ok = true;
  for (int s = 0; s < S;) {
    if (carry_row[size_t(s)] < 0) {
      ++s;
      continue;
    }
    int e = s;
    while (e + 1 < S && carry_row[size_t(e) + 1] == carry_row[size_t(s)]) ++e;
    const int owner = e + 1, row = carry_row[size_t(s)];
    ok &= owner < S && c[size_t(owner)].row <= row && row < c[size_t(owner) + 1].row;  // owner finishes the row
    for (int t = s; t <= e; ++t) run_first[size_t(t)] = s, run_owner[size_t(t)] = owner;
    s = e + 1;
  }
  for (int s = 0; s < S; ++s) {
    const merge::Coord c0 = c[size_t(s)], c1 = c[size_t(s) + 1];
    const merge::Run t = merge::tail_run(c0, c1, rp.data(), S, M, nnz);
    ok &= t.row == carry_row[size_t(s)] && t.first == run_first[size_t(s)] && t.owner == run_owner[size_t(s)];
    // head: s owns row c0.row, which a run that started in an earlier segment carried into s
    int want = -1;
    if (c0.row < c1.row)
      for (int t2 = 0; t2 < s; ++t2)
        if (carry_row[size_t(t2)] == c0.row && run_owner[size_t(t2)] == s) {
          want = run_first[size_t(t2)];
          break;
        }
    ok &= merge::head_first(s, c0, c1, rp.data(), S, M, nnz) == want;
  }
  CHECK(ok);
  if (!ok) std::fprintf(stderr, "  %s, %d segments: tail_run / head_first broken\n", name, S);
  ++checked;
}

// merge_items_for_budget: a plan that fits keeps its items; otherwise the smallest items that fit.
static void check_budget() {
  for (long long L : {1LL, 7LL, 1000LL, 74000000LL})
    for (int items : {1, 64, 256})
      for (int max_n : {16, 128, 512}) {
        const size_t seg = merge_bytes_per_segment(max_n);
        for (size_t budget : {size_t(0), size_t(1), seg - 1, seg, 10 * seg, size_t(512) << 20}) {
          const long long s_max = std::max<long long>(1, (long long)(budget / seg));
          const int r = merge_items_for_budget(L, items, max_n, budget);
          const long long S = (L + items - 1) / items;
          if (S <= s_max) {
            CHECK(r == items);  // (i) fits: unchanged
          } else {
            CHECK((L + r - 1) / r <= s_max);                        // (ii) fits ...
            CHECK(r == 1 || (L + (r - 1) - 1) / (r - 1) > s_max);   // ... and minimal
            if (budget < seg) CHECK(r == L);                        // (iii) S_max = 1
          }
          ++checked;
        }
      }
  for (int items : {1, 64})  // (iv) empty work list
    CHECK(merge_items_for_budget(0, items, 128, 0) == items);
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
    for (int S : {1, 2, 3, 7, 16, 64, 1000, 5000}) {
      check_partition(name, rp, S);
      check_runs(name, rp, S);
    }
  }
  check_segment_of();
  check_budget();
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
