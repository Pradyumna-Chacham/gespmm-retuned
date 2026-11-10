"""Rulebook selector (docs/PHASE3_IMPLEMENTATION.md section 6): a handful of readable threshold rules in
place of the kNN. R1 picks the decomposition (merge path or row split), R2-R4 pick (CF, RPB, VEC, SUB) for
row split. Thresholds are fitted by coordinate descent on the autotune sweep (X2) and the merge probe
(job 329227); there is no randomness, so reruns give identical files.

Python and C++ (include/rulebook_generated.hpp) must decide identically: every comparison is in double,
constants are written with repr(), and infinity means "rule off".
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import selector, stats

L2 = 32 * 2**20
MISS_Q = 0.5            # quality charged to a choice the sweep never measured
MERGE_CHUNK = 32        # segment size ("items") of the merge config (D-168)
INF = float("inf")

# Grids, ascending; the order of ROW_GRID is the coordinate-descent sweep order.
ROW_GRID = {
    "rho": [2, 3, 4, 5, 6, 8, 10, 12, 16, INF],
    "lam": [0, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4],
    "ga": [0, 2, 4, 8, 16, 32, INF],
    "gb": [0, 1, 2, 3, 4, 6, 8, INF],
    "delta": [0, 2, 4, 6, 8, 12, 16, 24, 32, INF],
    "rbig": [2, 4, 8],
}
ROW_OFF = {"rho": INF, "lam": 0, "ga": 0, "gb": 0, "delta": 0, "rbig": 4}   # every rule off
MERGE_GRID = {"beta": [2, 3, 4, 5, 6, 8, 10, 12, 16, INF], "nu": [16, 32, 64, 128, 256, 512, INF]}
MERGE_OFF = {"beta": INF, "nu": INF}
MAX_SWEEPS = 10
PARAM_DOC = {
    "rho": "skew threshold: skew = cov > rho", "lam": "bfit = K*N*4 <= lam * L2 (all of B fits in a share of L2)",
    "ga": "N <= 16: sub 16 if mean_deg <= ga else 32", "gb": "16 < N <= 32: sub 16 if mean_deg <= gb else 32",
    "delta": "VEC 2 if mean_deg <= delta (when B does not fit)", "rbig": "RPB when neither skewed nor B-fits",
    "beta": "R1: merge path if cov > beta", "nu": "R1: ... and N <= nu",
}


def merge_sub(n: int) -> int:
    return 8 if n <= 16 else 16 if n <= 32 else 32


def merge_cfg(n: int) -> tuple[int, int, int, int]:
    """merge_config(N) of torch_ext/gespmm_op.py (CF 2 / RPB 2 / VEC 1), through clamp."""
    return selector.clamp(2, 2, 1, merge_sub(n), n)


def row_rules(p: dict, mean_deg: float, cov: float, K: float, n: int) -> tuple[int, int, int, int]:
    skew = cov > p["rho"]
    bfit = float(K) * n * 4 <= p["lam"] * L2
    if n <= 32 and not skew:
        sub = 16 if mean_deg <= (p["ga"] if n <= 16 else p["gb"]) else 32
    else:
        sub = 32
    vec = 4 if bfit else (2 if mean_deg <= p["delta"] else 1)
    rpb = 1 if (skew or bfit) else p["rbig"]
    return selector.clamp(1, int(rpb), vec, sub, n)


def choose(p: dict, mean_deg: float, cov: float, K: float, n: int) -> dict:
    """decomp 0 = row split, 2 = merge path (1 stays reserved for binning, D-169)."""
    merge = bool(cov > p["beta"] and n <= p["nu"])
    return {"decomp": 2 if merge else 0, "items": MERGE_CHUNK if merge else 0,
            "row": row_rules(p, mean_deg, cov, K, n), "merge": merge_cfg(n)}


def explain(p: dict, mean_deg: float, cov: float, K: float, n: int) -> str:
    """Which rules fired, with the numbers (the C++ explain_rule says the same)."""
    c = choose(p, mean_deg, cov, K, n)
    out = [f"R1 merge: cov {cov:.3g} > {p['beta']:g} and N {n} <= {p['nu']:g}" if c["decomp"] == 2 else
           f"R1 row split: cov {cov:.3g} <= {p['beta']:g} or N {n} > {p['nu']:g}"]
    skew, bfit = cov > p["rho"], float(K) * n * 4 <= p["lam"] * L2
    out.append(f"skew: {'yes' if skew else 'no'} (cov {cov:.3g} vs {p['rho']:g})")
    out.append(f"bfit: {'yes' if bfit else 'no'} (B {float(K) * n * 4 / 2**20:.3g} MiB vs {p['lam'] * L2 / 2**20:g} MiB)")
    cf, rpb, vec, sub = c["row"]
    out.append(f"row split cf {cf} rpb {rpb} vec {vec} sub {sub} (mean_deg {mean_deg:.3g})")
    return "; ".join(out)


# ------------------------------------------------------------------ fitting
def argbest(scores: list) -> int:
    """Index of the best score; of a run of exactly tied neighbours, its middle (len // 2, upper on even runs)."""
    b = int(np.argmax(scores))
    lo = hi = b
    while lo > 0 and scores[lo - 1] == scores[b]:
        lo -= 1
    while hi + 1 < len(scores) and scores[hi + 1] == scores[b]:
        hi += 1
    return lo + (hi - lo + 1) // 2


def descend(grid: dict, off: dict, score) -> dict:
    """Coordinate descent: sweep the parameters in grid order, each to its best value with the others fixed."""
    p = dict(off)
    for _ in range(MAX_SWEEPS):
        old = dict(p)
        for k, vals in grid.items():
            p[k] = vals[argbest([score({**p, k: v}) for v in vals])]
        if p == old:
            break
    return p


class RowFit:
    """Row-split scoring over the (matrix, N) samples of a Dataset; q lookups are cached."""

    def __init__(self, ds: selector.Dataset):
        s = ds.samples.reset_index(drop=True)
        self.ds, self.s = ds, s
        self.mat, self.N = s["matrix"].values, s["N"].values.astype(int)
        self.deg, self.cov, self.K, self.to = s["mean_deg"].values, s["cov"].values, s["K"].values, s["t_oracle"].values
        self.by_mat = {}
        for i, m in enumerate(self.mat):
            self.by_mat.setdefault(m, []).append(i)
        self.cache = {}

    def q(self, i: int, cfg) -> float:
        k = (i, cfg)
        if k not in self.cache:
            t = selector.time_of(self.ds, self.mat[i], self.N[i], cfg)
            self.cache[k] = self.to[i] / t if np.isfinite(t) else np.nan
        return self.cache[k]

    def qs(self, p: dict, idx) -> np.ndarray:
        return np.array([self.q(i, row_rules(p, self.deg[i], self.cov[i], self.K[i], self.N[i])) for i in idx])

    def score(self, p: dict, idx) -> float:
        q = self.qs(p, idx)
        return stats.geomean(np.where(np.isnan(q), MISS_Q, q))

    def idx(self, mats) -> list:
        return [i for m in sorted(mats) for i in self.by_mat.get(m, [])]

    def fit(self, mats) -> dict:
        idx = self.idx(mats)
        p = descend(ROW_GRID, ROW_OFF, lambda p: self.score(p, idx))
        return p

    def unmeasured(self, p: dict, mats) -> int:
        return int(np.isnan(self.qs(p, self.idx(mats))).sum())


# ------------------------------------------------------------------ merge-probe cells
MERGE_RE = re.compile(r"_mp(\d+)$")
SUB_RE = re.compile(r"_sub(\d+)")


def merge_cells(paths: list, datasets: pd.DataFrame) -> pd.DataFrame:
    """One row per (matrix, N): best measured row-split time (all crc rows) and the merge_config(N) time
    (cf 2, rpb 2, vec 1, items 32 -- 33 counts, the carry budget raised the two largest matrices -- and
    sub 8 / 16 / 32 by N); correct rows only."""
    frames = []
    for path in paths:
        if os.path.basename(path).startswith("ncu_"):
            continue
        d = pd.read_csv(path, low_memory=False)
        if "kernel" in d.columns and "variant" in d.columns:
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["correct"] == 1) & d["N"].notna() & d["time_ms_med"].notna()].copy()
    d["N"] = d["N"].astype(int)
    row = d[d["kernel"] == "crc"].groupby(["matrix", "N"])["time_ms_med"].min().rename("t_row")
    m = d[d["kernel"] == "merge"].copy()
    m["sub"] = m["variant"].str.extract(SUB_RE)[0].fillna(32).astype(int)
    m = m[(m["cf"] == 2) & (m["rpb"] == 2) & (m["vec"] == 1) & m["chunk"].isin([32, 33])
          & (m["sub"] == m["N"].map(merge_sub))]
    mg = m.groupby(["matrix", "N"])["time_ms_med"].min().rename("t_merge")
    cells = pd.concat([row, mg], axis=1).dropna().reset_index()
    cells = cells.join(datasets[["mean_deg", "cov", "M", "K"]], on="matrix")
    return cells.dropna(subset=["cov"]).sort_values(["matrix", "N"]).reset_index(drop=True)


def merge_q(cells: pd.DataFrame, beta: float, nu: float) -> np.ndarray:
    use = (cells["cov"].values > beta) & (cells["N"].values <= nu)
    t = np.where(use, cells["t_merge"].values, cells["t_row"].values)
    return np.minimum(cells["t_row"].values, cells["t_merge"].values) / t


def fit_merge(cells: pd.DataFrame) -> dict:
    return descend(MERGE_GRID, MERGE_OFF, lambda p: stats.geomean(merge_q(cells, p["beta"], p["nu"])))


# ------------------------------------------------------------------ evaluation
def knn_row_times(ds: selector.Dataset, cells: pd.DataFrame, mats: set, spec: dict | None = None) -> np.ndarray:
    """Time of the kNN's row-split pick per merge cell (aligned with cells), leave-one-matrix-out: the kNN for
    matrix m is fitted on mats - {m}. NaN: matrix not in mats, no sample at that N, or the pick is unmeasured."""
    spec = spec or {"kind": "knn", "P": 6, "k": 3}
    mats = set(mats)
    port = selector.fit_spec(ds, mats, spec).port
    out = np.full(len(cells), np.nan)
    cm, cn = cells["matrix"].values, cells["N"].values
    for m in sorted(set(cm) & mats):
        rows = ds.samples[ds.samples["matrix"] == m]
        if rows.empty:
            continue
        picks = selector.fit_knn(ds, mats - {m}, port, k=spec["k"]).predict(rows)
        pick = {int(n): c for n, c in zip(rows["N"].values, picks)}
        for i in np.where(cm == m)[0]:
            if int(cn[i]) in pick:
                out[i] = selector.time_of(ds, m, int(cn[i]), pick[int(cn[i])])
    return out


def evaluate(ds: selector.Dataset, df: pd.DataFrame, cells: pd.DataFrame, model: str = "train",
             merge_split: bool = False, r1_row: str = "best") -> dict:
    """model "train": the row rules are fitted on the training split only (held-out numbers are honest);
    "all": fitted on every matrix, so the held-out numbers are in-sample. merge_split: with model "train",
    R1 is fitted on the training matrices' merge cells only (nov2026, where the cells cover the test matrices
    too); off, it uses every cell (the merge probe)."""
    train, test = selector.split(ds.samples)
    in_cells, r1_dropped = cells, 0
    if r1_row == "knn":
        mats = train if merge_split and model == "train" else set(ds.samples["matrix"])
        cells = cells.copy()
        cells["t_row_best"] = cells["t_row"]
        cells["t_row"] = knn_row_times(ds, cells, mats)
        r1_dropped = int(cells["t_row"].isna().sum())
        cells = cells[cells["t_row"].notna()].reset_index(drop=True)
    rf = RowFit(ds)
    row = rf.fit(train if model == "train" else train | test)
    merge = fit_merge(cells[cells["matrix"].isin(train)] if merge_split and model == "train" else cells)
    p = {**row, **merge}
    tri, tei = rf.idx(train), rf.idx(test)

    # held-out matrices: rulebook vs deployed kNN, paper default, best fixed config, kNN portfolio's ceiling
    spec = {"kind": "knn", "P": 6, "k": 3}
    model = selector.fit_spec(ds, train, spec)
    fixed = selector.best_fixed(ds, train)
    te = rf.s.iloc[tei]
    knn = model.predict(te)
    recs = []
    for i, kc in zip(tei, knn):
        m, n, to = rf.mat[i], int(rf.N[i]), rf.to[i]
        cfg = row_rules(p, rf.deg[i], rf.cov[i], rf.K[i], n)
        recs.append({"matrix": m, "N": n, "family": rf.s["family"][i], "chosen": selector.cfg_name(cfg), "t_oracle": to,
                     "t_rulebook": selector.time_of(ds, m, n, cfg), "t_knn": selector.time_of(ds, m, n, kc),
                     "t_paper": selector.time_of(ds, m, n, selector.clamp(*selector.PAPER_DEFAULT, n)),
                     "t_fixed": selector.time_of(ds, m, n, selector.clamp(*fixed, n))})
    held = pd.DataFrame(recs)
    for k in ("rulebook", "knn", "paper", "fixed"):
        held[f"q_{k}"] = held["t_oracle"] / held[f"t_{k}"]
    out = {"params": p, "train": sorted(train), "test": sorted(test), "held": held, "fixed": fixed, "knn_port": model.port,
           "ceiling": selector.ceiling(ds, test, model.port), "q_train": rf.score(row, tri), "q_test": rf.score(row, tei),
           "miss_train": rf.unmeasured(row, train), "miss_test": rf.unmeasured(row, test),
           "n_train": len(tri), "n_test": len(tei), "cells": cells if r1_row == "knn" else in_cells, "r1_dropped": r1_dropped}

    # leave-one-matrix-out, refitting per fold: over the training matrices, and over all matrices
    def lomo(mats):
        rows = []
        for m in sorted(mats):
            pm = rf.fit(set(mats) - {m})
            for i in rf.idx([m]):
                q = rf.q(i, row_rules(pm, rf.deg[i], rf.cov[i], rf.K[i], rf.N[i]))
                rows.append({"matrix": m, "N": int(rf.N[i]), "q_rulebook": MISS_Q if np.isnan(q) else q})
        return pd.DataFrame(rows)
    out["lomo_train"] = lomo(train)
    out["lomo"] = lomo(set(rf.mat))

    # R1 on the merge cells
    cm = sorted(cells["matrix"].unique())
    qm = []
    for m in cm:
        mp = fit_merge(cells[cells["matrix"] != m])
        sub = cells[cells["matrix"] == m]
        qm.extend(merge_q(sub, mp["beta"], mp["nu"]))
    out["merge"] = {"rule": stats.geomean(merge_q(cells, merge["beta"], merge["nu"])),
                    "row_only": stats.geomean(merge_q(cells, INF, INF)), "merge_only": stats.geomean(merge_q(cells, -1, INF)),
                    "lomo": stats.geomean(qm), "n_cells": len(cells), "n_matrices": len(cm)}

    # how often each branch fires (all X2 samples)
    ch = [row_rules(p, rf.deg[i], rf.cov[i], rf.K[i], rf.N[i]) for i in range(len(rf.N))]
    skew = rf.cov > p["rho"]
    bfit = rf.K.astype(float) * rf.N * 4 <= p["lam"] * L2
    sub_small = rf.N <= 32
    c = np.array(ch)
    freq = [("skew", skew.mean()), ("bfit", bfit.mean()),
            ("sub 16 (N <= 32)", (c[sub_small, 3] == 16).mean()), ("sub 32 (N <= 32)", (c[sub_small, 3] == 32).mean()),
            ("VEC 4", (c[:, 2] == 4).mean()), ("VEC 2", (c[:, 2] == 2).mean()), ("VEC 1", (c[:, 2] == 1).mean())]
    freq += [(f"RPB {r}", (c[:, 1] == r).mean()) for r in sorted(set(c[:, 1]))]
    cm_ = [choose(p, d, cv, k, int(n)) for d, cv, k, n in zip(cells["mean_deg"], cells["cov"], cells["K"], cells["N"])]
    freq.append(("R1 merge (merge cells)", np.mean([x["decomp"] == 2 for x in cm_])))
    freq.append(("R1 merge (X2 samples)", np.mean([choose(p, rf.deg[i], rf.cov[i], rf.K[i], rf.N[i])["decomp"] == 2 for i in range(len(rf.N))])))
    out["freq"] = pd.DataFrame(freq, columns=["rule", "share"])
    out["samples"] = rf.s
    return out


# ------------------------------------------------------------------ C++ export
def _d(v: float) -> str:
    return "std::numeric_limits<double>::infinity()" if v == INF else repr(float(v))


def to_cpp(p: dict, meta: dict) -> str:
    info = "\n".join(f"//   {k}: {v}" for k, v in meta.items())
    consts = "\n".join(f"inline constexpr double k{k[0].upper()}{k[1:]} = {_d(p[k])};  // {PARAM_DOC[k]}" for k in
                       ("rho", "lam", "ga", "gb", "delta", "rbig", "beta", "nu"))
    return f"""// GENERATED by scripts/analysis/train_rules.py. Do not edit by hand; re-run the script.
//
// Rulebook selector (docs/PHASE3_IMPLEMENTATION.md section 6): R1 picks merge path or row split, R2-R4 pick
// (CF, RPB, VEC, SUB) for row split. Same decisions as scripts/analysis/ana/rules.py, which fitted the constants.
{info}
#pragma once
#include <cstddef>
#include <cstdio>
#include <limits>

#include "features.hpp"

namespace gespmm::rules {{

struct SelectedRule {{
  int cf, rpb, vec, sub;
}};

// decomp 0 = row split, 2 = merge path (1 stays reserved for binning); the config to run is
// decomp == 2 ? merge : row. `items` is the merge segment size (0 for row split).
struct RuleChoice {{
  int decomp;
  int items;
  SelectedRule row;
  SelectedRule merge;
}};

inline constexpr double kL2Bytes = 32.0 * 1024 * 1024;
inline constexpr int kMergeItems = {MERGE_CHUNK};  // D-168
{consts}

// Sub-warp only for N <= 32 (CF, VEC <= 2 there); never wider than N; VEC must divide N
// (same rule as scripts/analysis/ana/selector.py::clamp).
inline SelectedRule clamp(SelectedRule c, int N) {{
  if (N > 32) c.sub = 32;
  if (c.sub != 32) {{
    c.cf = c.cf < 2 ? c.cf : 2;
    c.vec = c.vec < 2 ? c.vec : 2;
  }}
  while (c.sub * c.cf * c.vec > N && (c.cf > 1 || c.vec > 1)) {{
    if (c.vec > 1) c.vec /= 2;
    else c.cf /= 2;
  }}
  if (N % c.vec) c.vec = 1;
  return c;
}}

inline bool rule_skew(const Features& f) {{ return f.cov > kRho; }}
inline bool rule_bfit(const Features& f, int N) {{ return double(f.K) * N * 4 <= kLam * kL2Bytes; }}
inline bool rule_merge(const Features& f, int N) {{ return f.cov > kBeta && double(N) <= kNu; }}

inline RuleChoice select_rule(const Features& f, int N) {{
  RuleChoice r{{}};
  const bool skew = rule_skew(f), bfit = rule_bfit(f, N);
  int sub = 32;
  if (N <= 32 && !skew) sub = f.mean_deg <= (N <= 16 ? kGa : kGb) ? 16 : 32;
  const int vec = bfit ? 4 : (f.mean_deg <= kDelta ? 2 : 1);
  const int rpb = (skew || bfit) ? 1 : int(kRbig);
  r.row = clamp({{1, rpb, vec, sub}}, N);
  r.merge = clamp({{2, 2, 1, N <= 16 ? 8 : N <= 32 ? 16 : 32}}, N);  // merge_config(N) of the PyTorch op (D-171)
  if (rule_merge(f, N)) {{
    r.decomp = 2;
    r.items = kMergeItems;
  }}
  return r;
}}

// Names each rule that fired with the numbers; starts with the R1 verdict. Writes into buf (truncated to n).
inline const char* explain_rule(const Features& f, int N, char* buf, std::size_t n) {{
  const RuleChoice r = select_rule(f, N);
  const bool merge = r.decomp == 2;
  int w = std::snprintf(buf, n, "R1 %s: cov %.3g %s %g, N %d %s %g", merge ? "merge" : "row split", f.cov,
                        f.cov > kBeta ? ">" : "<=", kBeta, N, double(N) <= kNu ? "<=" : ">", kNu);
  if (w < 0 || std::size_t(w) >= n) return buf;
  std::snprintf(buf + w, n - std::size_t(w), "; skew %s (cov %.3g vs %g); bfit %s (B %.3g MiB vs %.3g MiB); row split cf %d rpb %d vec %d sub %d (mean_deg %.3g)",
                rule_skew(f) ? "yes" : "no", f.cov, kRho, rule_bfit(f, N) ? "yes" : "no", double(f.K) * N * 4 / 1048576.0,
                kLam * kL2Bytes / 1048576.0, r.row.cf, r.row.rpb, r.row.vec, r.row.sub, f.mean_deg);
  return buf;
}}

}}  // namespace gespmm::rules
"""


def cases_cpp(p: dict, samples: pd.DataFrame, cells: pd.DataFrame) -> str:
    f = lambda v: repr(float(v))  # noqa: E731
    lines = ["// GENERATED by scripts/analysis/train_rules.py: Python's choices, which the C++ rulebook must match.",
             "// {mean_deg, cov, M, K, N, decomp, {row cf, rpb, vec, sub}, {merge cf, rpb, vec, sub}}"]
    for src, rows in (("X2", samples), ("merge cell", cells)):
        for r in rows.itertuples(index=False):
            c = choose(p, r.mean_deg, r.cov, r.K, int(r.N))
            lines.append(f"    {{{f(r.mean_deg)}, {f(r.cov)}, {int(r.M)}, {int(r.K)}, {int(r.N)}, {c['decomp']}, "
                         f"{{{', '.join(map(str, c['row']))}}}, {{{', '.join(map(str, c['merge']))}}}}},  // {src}: {r.matrix}")
    return "\n".join(lines) + "\n"


def load_merge_cells(pattern: str, datasets_path: str) -> pd.DataFrame:
    feats = pd.read_csv(datasets_path).set_index("matrix")
    return merge_cells(sorted(glob.glob(pattern)), feats)
