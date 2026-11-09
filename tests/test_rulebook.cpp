// The generated C++ rulebook must choose exactly what Python's ana/rules.py chose, for every X2 sample and
// every merge-probe cell; every choice must be a valid configuration for its N, and explain_rule must
// start with the R1 verdict.
#include <cstdio>
#include <cstring>

#include "check.hpp"
#include "features.hpp"
#include <rulebook_generated.hpp>

using namespace gespmm;
using gespmm::rules::SelectedRule;

struct Case {
  double mean_deg, cov;
  int M, K, N;
  int decomp;
  SelectedRule row, merge;
};

static const Case kCases[] = {
#include <rulebook_cases.inc>
};

static bool same(const SelectedRule& a, const SelectedRule& b) {
  return a.cf == b.cf && a.rpb == b.rpb && a.vec == b.vec && a.sub == b.sub;
}

static bool valid(const SelectedRule& s, int N) {
  return (s.sub * s.cf * s.vec <= N || (s.cf == 1 && s.vec == 1)) && (s.sub == 32 || N <= 32) && N % s.vec == 0;
}

int main() {
  int n = 0, merges = 0;
  char buf[512];
  for (const Case& c : kCases) {
    Features f;
    f.mean_deg = c.mean_deg;
    f.cov = c.cov;
    f.M = c.M;
    f.K = c.K;
    const rules::RuleChoice r = rules::select_rule(f, c.N);
    const bool ok = r.decomp == c.decomp && same(r.row, c.row) && same(r.merge, c.merge);
    CHECK(ok);
    if (!ok)
      std::fprintf(stderr, "  case %d (N=%d): C++ decomp %d row {%d,%d,%d,%d} vs Python decomp %d row {%d,%d,%d,%d}\n", n, c.N,
                   r.decomp, r.row.cf, r.row.rpb, r.row.vec, r.row.sub, c.decomp, c.row.cf, c.row.rpb, c.row.vec, c.row.sub);
    CHECK(valid(r.row, c.N));
    CHECK(valid(r.merge, c.N));
    CHECK(r.decomp == 0 || r.decomp == 2);
    CHECK(r.items == (r.decomp == 2 ? rules::kMergeItems : 0));
    const char* e = rules::explain_rule(f, c.N, buf, sizeof buf);
    CHECK(e == buf && std::strncmp(e, r.decomp == 2 ? "R1 merge" : "R1 row split", r.decomp == 2 ? 8 : 12) == 0);
    merges += r.decomp == 2;
    ++n;
  }
  CHECK(merges > 0 && merges < n);  // both branches are exercised
  // clamp on its own
  SelectedRule c = rules::clamp({4, 1, 4, 16}, 32);  // sub-warp keeps CF, VEC <= 2 and fits N
  CHECK(c.sub == 16 && c.cf * c.vec * 16 <= 32);
  c = rules::clamp({2, 2, 1, 8}, 128);  // sub-warp is dropped above N = 32
  CHECK(c.sub == 32);
  std::printf("%d rulebook cases match (%d merge)\n", n, merges);
  return test_exit();
}
