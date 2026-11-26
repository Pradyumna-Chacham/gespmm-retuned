// The generated C++ selector must choose exactly what the Python model chose, for every
// training/test sample (with and without merge-path members, every N bucket), and every row-split choice must be
// a valid configuration for its N.
#include <cstdio>

#include "check.hpp"
#include "features.hpp"
#include <selector_generated.hpp>

using namespace gespmm;

struct Case {
  double mean_deg, cov, frac_lt32;
  int M, N;
  bool row_only;
  SelectedConfig expected;
};

static const Case kCases[] = {
#include <selector_cases.inc>  // <>: a GESPMM_SELECTOR_DIR copy wins over tests/
};

int main() {
  int n = 0, n_merge = 0;
  for (const Case& c : kCases) {
    Features f;
    f.mean_deg = c.mean_deg;
    f.cov = c.cov;
    f.frac_lt32 = c.frac_lt32;
    f.M = c.M;
    const SelectedConfig s = select_config(f, c.N, c.row_only);
    const bool same =
        s.cf == c.expected.cf && s.rpb == c.expected.rpb && s.vec == c.expected.vec && s.sub == c.expected.sub &&
        s.items == c.expected.items;
    CHECK(same);
    if (!same)
      std::fprintf(stderr, "  case %d (N=%d, row_only=%d): C++ {%d,%d,%d,%d,%d} vs Python {%d,%d,%d,%d,%d}\n", n, c.N,
                   int(c.row_only), s.cf, s.rpb, s.vec, s.sub, s.items, c.expected.cf, c.expected.rpb, c.expected.vec,
                   c.expected.sub, c.expected.items);
    CHECK(s.items >= 0 && !(c.row_only && s.items > 0));  // row_only never returns merge path
    if (s.items == 0) {  // row split: clamp_config's guarantees (a merge member is valid where the model may pick it)
      CHECK(s.sub * s.cf * s.vec <= c.N || (s.cf == 1 && s.vec == 1));  // never wider than N
      CHECK(s.sub == 32 || c.N <= 32);                                  // sub-warp only at small N
      CHECK(c.N % s.vec == 0);
    }
    n_merge += s.items > 0;
    ++n;
  }
  // clamp_config on its own
  SelectedConfig c = clamp_config({8, 4, 4}, 16);
  CHECK(c.cf == 1 && c.vec == 1 && c.rpb == 4);
  c = clamp_config({2, 8, 4}, 256);
  CHECK(c.cf == 2 && c.vec == 4);
  c = clamp_config({1, 2, 4}, 100);  // 100 % 4 == 0 but 32*4 > 100 -> vec 2 (64 <= 100), 100 % 2 == 0
  CHECK(c.cf == 1 && c.vec == 2);
  c = clamp_config({2, 4, 1, 8}, 16);  // sub-warp kept at small N: 8 lanes x CF 2 = 16 columns
  CHECK(c.sub == 8 && c.cf == 2 && c.vec == 1);
  c = clamp_config({2, 4, 1, 8}, 128);  // ... and dropped above N = 32
  CHECK(c.sub == 32 && c.cf == 2);
  c = clamp_config({4, 4, 4, 16}, 32);  // sub-warp instantiations cover CF, VEC <= 2
  CHECK(c.sub == 16 && c.cf * c.vec * 16 <= 32);
  c = clamp_config({2, 2, 1, 8, 128}, 300);  // merge members pass through untouched
  CHECK(c.cf == 2 && c.rpb == 2 && c.vec == 1 && c.sub == 8 && c.items == 128);
  c = clamp_config({2, 4, 1, 8}, 16);  // items defaults to 0 (row split)
  CHECK(c.items == 0);
  std::printf("%d selector cases match (%d merge-path picks)\n", n, n_merge);
  return test_exit();
}
