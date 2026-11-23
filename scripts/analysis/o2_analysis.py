"""O2 analysis (docs/review/O2_SPEC.md, GPU.md O2): the software-pipelined inner loop (`pipe` knob), RTX 5060 Ti, warm.

  .venv/bin/python scripts/analysis/o2_analysis.py   -> results/analysis_o2/{SUMMARY.md, cells.csv}

Reads results/raw/O2/gpu_*.csv (one process per matrix, so every ratio is same-run). One (matrix, N) is a cell.
For P in 1 (prefetch next tile / chunk), 2 (batched B loads), 3 (both):
  auto_gain_P  = auto / auto_ppP          auto = R1's choice (merge path or the kNN row split); > 1: pipe faster
  merge_gain_P = M / M_ppP                M = crc_cf2_rpb4_v1_ldg1_sw0_mp32, the fixed merge config on every matrix
W / T / L: pipe faster / tie / slower beyond the same-run tie band. Only status == ok & correct == 1 rows count; a
cell needs both members of a pair. `auto_ppP` is absent where auto's choice has no pipe kernel (sub-warp at N <= 32).
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import load, stats  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "results", "raw", "O2")
OUT = os.path.join(REPO, "results", "analysis_o2")
M = "crc_cf2_rpb4_v1_ldg1_sw0_mp32"
PIPES = (1, 2, 3)


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def wtl_of(ratio, cv_a, cv_b) -> str:
    """ratio = base / pipe (> 1: pipe faster)."""
    if not np.isfinite(ratio):
        return ""
    t = stats.tie_threshold(cv_a, cv_b)
    return "W" if ratio > 1 + t else ("L" if ratio < 1 / (1 + t) else "T")


def wtl(s) -> str:
    v = s.value_counts()
    return f"{v.get('W', 0)}/{v.get('T', 0)}/{v.get('L', 0)}"


def main() -> None:
    fs = [f for f in sorted(glob.glob(os.path.join(RAW, "gpu_*.csv"))) if os.path.getsize(f) > 0]
    if not fs:
        print(f"no CSVs in {RAW}")
        return
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    d = d[d.timing_mode == "warm"].copy()
    for c in ("time_ms_med", "time_ms_cv", "N"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["N"] = d.N.astype(int)
    ok = d[(d.status == "ok") & (d.correct == 1)]
    t = ok.groupby(["matrix", "N", "variant"]).time_ms_med.min()
    cv = ok.groupby(["matrix", "N", "variant"]).time_ms_cv.min()
    cus = ok[ok.variant.str.startswith("cusparse")].groupby(["matrix", "N"]).time_ms_med.min()

    def get(s, m, n, v):
        return s.get((m, n, v), np.nan)

    cells = []
    for (m, n) in sorted(set(ok.groupby(["matrix", "N"]).groups)):
        r = dict(matrix=m, N=n, family=load.family(m), cus=cus.get((m, n), np.nan),
                 auto=get(t, m, n, "auto"), merge=get(t, m, n, M))
        for p in PIPES:
            for key, base, var in (("auto", "auto", f"auto_pp{p}"), ("merge", M, f"{M}_pp{p}")):
                tb, tp = get(t, m, n, base), get(t, m, n, var)
                r[f"{key}_pp{p}"] = tp
                g = tb / tp if np.isfinite(tb) and np.isfinite(tp) and tp > 0 else np.nan
                r[f"{key}_gain_{p}"] = g
                r[f"{key}_wtl_{p}"] = wtl_of(g, get(cv, m, n, base), get(cv, m, n, var))
        cells.append(r)
    c = pd.DataFrame(cells)
    if c.empty:
        print("no ok cells")
        return
    os.makedirs(OUT, exist_ok=True)
    c.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    def stat_row(label, g, key, p):
        x = g[f"{key}_gain_{p}"]
        return f"| {label} | {x.notna().sum()} | {gmean(x):.3f} | {wtl(g[f'{key}_wtl_{p}'])} |"

    hdr = "| group | cells | geomean gain | W/T/L |"
    sep = "|---|---|---|---|"
    big = c[c.N >= 64]
    L = ["# O2: software-pipelined inner loop (RTX 5060 Ti, warm, same run)", "",
         f"{c.matrix.nunique()} matrices, {len(c)} cells (N = {', '.join(map(str, sorted(c.N.unique())))}). "
         "Gain = pipe-0 time ÷ pipe-P time (> 1: pipe faster), geomean; W = pipe faster beyond the same-run tie band. "
         f"`auto`: R1's choice (merge path or kNN row split); merge config: `{M}`.", ""]
    best = {}
    for key, title in (("auto", "auto"), ("merge", f"merge config {M}")):
        for p in PIPES:
            L += [f"## {title}, pipe {p}", "", "### Overall", "", hdr, sep,
                  stat_row("all", c, key, p), stat_row("N >= 64", big, key, p), "", "### By N", "", hdr, sep]
            L += [stat_row(f"N={n}", g, key, p) for n, g in c.groupby("N")]
            L += ["", "### By family", "", hdr, sep]
            L += [stat_row(f, g, key, p) for f, g in c.groupby("family")]
            L += [""]
    # best P for auto: largest geomean at N >= 64
    gm = {p: gmean(big[f"auto_gain_{p}"]) for p in PIPES}
    valid = {p: v for p, v in gm.items() if np.isfinite(v)}
    bp = max(valid, key=valid.get) if valid else None
    for key in ("auto", "merge"):
        L += [f"## Worst 20 cells, {key}", ""]
        for p in PIPES:
            w = c[c[f"{key}_gain_{p}"].notna()].sort_values(f"{key}_gain_{p}").head(20)
            L += [f"### pipe {p}", "",
                  w[["matrix", "family", "N", key, f"{key}_pp{p}", f"{key}_gain_{p}"]].to_markdown(index=False, floatfmt=".4g"), ""]
    L += ["## auto ÷ cuSPARSE before and after (best pipe)", ""]
    if bp is None:
        L += ["no auto pipe cells"]
    else:
        both = c[c[f"auto_pp{bp}"].notna() & c.auto.notna() & c.cus.notna()]
        L += [f"best P = {bp} (largest N >= 64 geomean of auto_gain)", "", "| group | cells | auto vs cuSPARSE before | after |", "|---|---|---|---|"]
        for label, g in [("all", both), ("N >= 64", both[both.N >= 64])] + [(f"N={n}", g) for n, g in both.groupby("N")]:
            L += [f"| {label} | {len(g)} | {gmean(g.cus / g.auto):.3f} | {gmean(g.cus / g[f'auto_pp{bp}']):.3f} |"]
    L += [""]
    L += ["## Acceptance (GPU.md O2: >= 5 % geomean at N >= 64, no family loses > 3 %)", ""]
    if bp is None:
        L += ["no auto pipe cells to judge"]
    else:
        fam = big.groupby("family")[f"auto_gain_{bp}"].apply(gmean).dropna()
        x, y = gm[bp], (float(fam.min()) if len(fam) else float("nan"))
        L += [f"best P = {bp}",
              f"geomean at N >= 64 = {x:.3f} (>= 1.05? {'yes' if x >= 1.05 else 'no'})",
              f"worst family geomean = {y:.3f} (>= 0.97? {'yes' if y >= 0.97 else 'no'})"
              + (f" [{fam.idxmin()}]" if len(fam) else "")]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
