"""F21 for the final campaign (D-204): `auto` and the paper's configuration against the best cuSPARSE algorithm on six
GPUs, from the per-experiment cells written by z1_analysis.py (results/analysis_final/<exp>/cells.csv, warm rows).

  .venv/bin/python scripts/analysis/final_xgen.py   -> results/analysis_final/figures/F21_final.{png,pdf,csv}

The 5060 Ti and RTX PRO 6000 rows use build-arc-seltrain (selector refit on the training split); the other four GPUs
use the deployed build (selector trained on all matrices), so their numbers are in-sample. Geomean over warm cells;
the whiskers are a 95 % bootstrap interval over matrices (2,000 resamples, seed 0).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana.plots import FigureWriter, OURS, PAPER, INK2, plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIN = os.path.join(REPO, "results", "analysis_final")
# oldest architecture first
GPUS = [("XP4", "P4000", "Pascal"), ("X2080", "2080 Super", "Turing"), ("XA4", "A4000", "Ampere"),
        ("X4060", "4060 Ti", "Ada"), ("H1", "5060 Ti", "Blackwell"), ("HP27", "PRO 6000", "Blackwell")]
SYNTH = ("grid", "rmat", "paper_er", "size")


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def boot(cells: pd.DataFrame, col: str, rng) -> tuple[float, float]:
    """95 % interval of the geomean, resampling matrices (all N of a matrix move together)."""
    by = {m: np.log((g.cus_best / g[col]).to_numpy()) for m, g in cells.groupby("matrix")}
    keys = list(by)
    est = []
    for _ in range(2000):
        pick = rng.integers(0, len(keys), len(keys))
        v = np.concatenate([by[keys[i]] for i in pick])
        v = v[np.isfinite(v)]
        est.append(np.exp(v.mean()))
    return tuple(np.percentile(est, [2.5, 97.5]))


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for exp, gpu, arch in GPUS:
        f = os.path.join(FIN, exp, "cells.csv")
        if not os.path.exists(f):
            print(f"skip {exp}: no {f}")
            continue
        c = pd.read_csv(f)
        w = c[c.timing_mode == "warm"]
        real = w[~w.family.isin(SYNTH)]
        for lab, s, col in (("auto, all matrices", w, "auto"), ("auto, real graphs", real, "auto"),
                            ("paper config, all matrices", w, "paper")):
            lo, hi = boot(s, col, rng)
            rows.append({"exp": exp, "gpu": gpu, "arch": arch, "series": lab, "cells": len(s),
                         "speedup": gmean(s.cus_best / s[col]), "ci_lo": lo, "ci_hi": hi})
    d = pd.DataFrame(rows)
    fw = FigureWriter(FIN)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    order = [g for _, g, _ in GPUS if g in set(d.gpu)]
    x = {g: i for i, g in enumerate(order)}
    style = {"auto, all matrices": (OURS, "o", "full", -0.18), "auto, real graphs": (OURS, "o", "none", 0.0),
             "paper config, all matrices": (PAPER, "s", "full", 0.18)}
    for lab, (color, mk, fill, dx) in style.items():
        s = d[d.series == lab]
        xs = [x[g] + dx for g in s.gpu]
        ax.errorbar(xs, s.speedup, yerr=[s.speedup - s.ci_lo, s.ci_hi - s.speedup], fmt=mk, color=color,
                    mfc=color if fill == "full" else "white", mec=color, ms=5, elinewidth=1, capsize=0, label=lab)
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\n{d[d.gpu == g].arch.iloc[0]}" for g in order], fontsize=6.5)
    ax.set_ylabel("speedup over best cuSPARSE\n(geomean, warm)")
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=0.8, handletextpad=0.3)
    fw.save(fig, "F21_final", d)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
