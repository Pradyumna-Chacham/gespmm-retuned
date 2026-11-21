"""G10 analysis (docs/review/GPU.md G10): does column-major cuSPARSE beat the row-major baseline we report?

  .venv/bin/python scripts/analysis/g10_analysis.py   -> results/analysis_g10/{SUMMARY.md, cells.csv}

One (matrix, N) is a cell; G10 is one process per matrix, so every row / col comparison is same-run.
  row       best of the 4 row-major cuSPARSE algorithms (the baseline in every headline)
  col       best of the 4 column-major ones (cusparse_col_*); time excludes the B transpose
  gain      row / min(row, col): how much faster the baseline gets if column-major is allowed (>= 1)
  adj_auto  Z1 same-run auto / cus_best (warm) divided by gain: the headline if cuSPARSE may pick column-major
  xpose     preprocess_ms of the col variant (one B transpose) / its SpMM time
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
RAW = os.path.join(REPO, "results", "raw")
OUT = os.path.join(REPO, "results", "analysis_g10")
SYNTH = ["grid", "rmat", "paper_er", "size"]


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def main() -> None:
    fs = sorted(glob.glob(os.path.join(RAW, "G10", "gpu_*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    status = d.groupby(["variant", "status"]).size().unstack(fill_value=0)
    d = d[d.status == "ok"].copy()
    for c in ("time_ms_med", "time_ms_cv", "preprocess_ms", "N"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["col"] = d.variant.str.startswith("cusparse_col")
    key = ["matrix", "N"]
    best = d.sort_values("time_ms_med").groupby(key + ["col"]).head(1)
    r = best[~best.col].set_index(key)
    c = best[best.col].set_index(key)
    m = pd.DataFrame({"row": r.time_ms_med, "row_cv": r.time_ms_cv, "row_alg": r.variant,
                      "col": c.time_ms_med, "col_cv": c.time_ms_cv, "col_alg": c.variant,
                      "xpose_ms": c.preprocess_ms}).dropna(subset=["row", "col"]).reset_index()
    m["family"] = m.matrix.map(load.family)
    m["col_over_row"] = m.col / m.row          # > 1: column-major slower
    m["gain"] = m.row / np.minimum(m.row, m.col)
    m["xpose"] = m.xpose_ms / m.col
    thr = [stats.tie_threshold(a, b) for a, b in zip(m.row_cv, m.col_cv)]
    m["wtl"] = ["W" if r_ > 1 + t else ("L" if r_ < 1 / (1 + t) else "T") for r_, t in zip(m.row / m.col, thr)]  # W: col faster

    # Z1 headline, warm, same-run auto / cus_best
    z1p = os.path.join(REPO, "results", "analysis_z1", "cells.csv")
    if os.path.exists(z1p):
        z = pd.read_csv(z1p)
        z = z[z.timing_mode == "warm"].assign(auto_vs_cus=lambda t: t.cus_best / t.auto)[["matrix", "N", "auto_vs_cus"]]
    else:
        z = None
    if z is not None:
        m = m.merge(z, on=key, how="left")
        m["adj_auto"] = m.auto_vs_cus / m.gain

    os.makedirs(OUT, exist_ok=True)
    m.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    def wtl(g):
        v = g.wtl.value_counts()
        return f"{v.get('W', 0)}/{v.get('T', 0)}/{v.get('L', 0)}"

    def row(label, g):
        s = (f"| {label} | {len(g)} | {gmean(g.col_over_row):.3f} | {wtl(g)} | {gmean(g.gain):.4f} | "
             f"{(g.gain > 1.01).mean() * 100:.1f}% | {g.gain.max():.3f} |")
        if "adj_auto" in g:
            s += f" {gmean(g.auto_vs_cus):.3f} → {gmean(g.adj_auto):.3f} |"
        return s

    hdr = ("| group | cells | col ÷ row (geomean) | col W/T/L | gain | cells gain > 1% | max gain |"
           + (" auto ÷ cuSPARSE → with col |" if "adj_auto" in m else ""))
    sep = "|" + "---|" * (hdr.count("|") - 1)
    real = m[~m.family.isin(SYNTH)]
    L = ["# G10: column-major cuSPARSE (RTX 5060 Ti, warm, same run)", "",
         f"{m.matrix.nunique()} matrices, {len(m)} cells. W = column-major faster beyond the same-run tie band.", "",
         "## Status counts", "", status.to_markdown(), "",
         "## Overall", "", hdr, sep, row("all", m), row("real graphs", real), "",
         "## By N", "", hdr, sep] + [row(f"N={n}", g) for n, g in m.groupby("N")] + [
         "", "## By family", "", hdr, sep] + [row(f, g) for f, g in m.groupby("family")] + [
         "", "## Winning algorithm", "",
         "row-major: " + ", ".join(f"{k} {v}" for k, v in m.row_alg.value_counts().items()),
         "", "column-major: " + ", ".join(f"{k} {v}" for k, v in m.col_alg.value_counts().items()), "",
         "## Transpose cost (one B transpose ÷ column-major SpMM time)", "",
         f"geomean {gmean(m.xpose):.3f}, median {m.xpose.median():.3f}; "
         f"cells where col wins even before the transpose: {(m.wtl == 'W').sum()}, "
         f"and after adding it: {((m.col + m.xpose_ms) * (1 + 0.01) < m.row).sum()}", "",
         "## Cells where column-major wins", "",
         m[m.wtl == "W"].sort_values("gain", ascending=False)[["matrix", "family", "N", "row", "col", "gain", "col_alg", "xpose"]]
         .head(30).to_markdown(index=False, floatfmt=".4g")]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
