// Top-k version of the SEL2 kNN selector (include/selector_generated.hpp): the portfolio members ranked by the same
// geomean vote, best first, clamped to N and de-duplicated. Hand-written; it only reads the generated header's knn::
// tables, so it works with any generated header (e.g. one swapped in through GESPMM_SELECTOR_DIR).
// Mirrors scripts/analysis/ana/sel_eval_hybrid.py::ranked_cfgs.
#pragma once
#include <algorithm>
#include <cmath>

#include "selector_generated.hpp"

namespace gespmm {

// The selector's ranking over the merge-capable portfolio (knn::): up to k distinct configs, best first.
// Rank 1 equals select_config(f, N, false) exactly. Returns the count written to out[0..k).
inline int select_topk(const Features& f, int N, int k, SelectedConfig* out) {
  constexpr int kF = 5;
  const double raw[kF] = {std::log2(std::max(f.mean_deg, 1e-9)), f.cov, std::log2(double(N)), f.frac_lt32,
                          std::log2(double(std::max(f.M, 1)))};
  double x[kF];
  for (int j = 0; j < kF; ++j) x[j] = (raw[j] - knn::kMu[j]) / knn::kSd[j];
  int idx[knn::kK];
  double dist[knn::kK];
  int n = 0;
  for (int i = 0; i < knn::kN; ++i) {  // the kK nearest samples; on equal distance the earlier one wins
    double d = 0.0;
    for (int j = 0; j < kF; ++j) {
      const double t = knn::kX[i][j] - x[j];
      d += t * t;
    }
    if (n < knn::kK || d < dist[n - 1]) {
      int p = n < knn::kK ? n++ : knn::kK - 1;
      while (p > 0 && dist[p - 1] > d) {
        dist[p] = dist[p - 1];
        idx[p] = idx[p - 1];
        --p;
      }
      dist[p] = d;
      idx[p] = i;
    }
  }
  const int bucket = (N > 16) + (N > 32) + (N > 64) + (N > 128) + (N > 256);
  int order[knn::kP];
  double score[knn::kP];
  int m = 0;
  for (int pass = 0; pass < 2 && m == 0; ++pass) {  // pass 1: no availability mask, row-split members only
    for (int c = 0; c < knn::kP; ++c) {
      if (pass == 0 && !((knn::kAvail[c] >> bucket) & 1u)) continue;
      if (pass == 1 && knn::kPort[c].items > 0) continue;
      double s = 0.0;
      int cnt = 0;
      for (int a = 0; a < n; ++a) {
        const double q = knn::kQ[idx[a]][c];
        if (q > 0.0) {
          s += std::log(q);
          ++cnt;
        }
      }
      if (cnt > 0) {
        order[m] = c;
        score[c] = std::exp(s / cnt);
        ++m;
      }
    }
  }
  // score descending, member index ascending on ties: a stable insertion sort over index order, strict >
  for (int i = 1; i < m; ++i) {
    const int v = order[i];
    int p = i;
    while (p > 0 && score[order[p - 1]] < score[v]) {
      order[p] = order[p - 1];
      --p;
    }
    order[p] = v;
  }
  int cnt = 0;
  for (int i = 0; i < m && cnt < k; ++i) {
    const SelectedConfig c = clamp_config(knn::kPort[order[i]], N);
    bool dup = false;
    for (int j = 0; j < cnt; ++j)
      dup |= out[j].cf == c.cf && out[j].rpb == c.rpb && out[j].vec == c.vec && out[j].sub == c.sub && out[j].items == c.items;
    if (!dup) out[cnt++] = c;
  }
  if (cnt == 0 && k > 0) out[cnt++] = clamp_config(SelectedConfig{2, 8, 1, 32, 0}, N);  // the paper's configuration
  return cnt;
}

}  // namespace gespmm
