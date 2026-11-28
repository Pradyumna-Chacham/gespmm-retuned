"""G9 analysis (docs/review/GPU.md G9): end-to-end 2-layer GCN, ours against torch.sparse, DGL and PyG.

  .venv/bin/python scripts/analysis/g9_analysis.py   -> results/analysis_g9/{SUMMARY.md, cells.csv}

Reads results/raw/G9/torch_gcn_<gpu>.csv. One (gpu, graph, hidden) is a cell. Every ratio is baseline time ÷ ours
(> 1: ours faster). "best baseline" is the fastest of the external backends present on that GPU (torch.sparse,
DGL, torch_sparse / pyg_sparse, pyg_scatter), chosen per cell. epoch = forward + backward + Adam step, 200 epochs
(median); agg = one aggregation A·H at width `hidden` (median of 100). spmm_share = 2 (agg + agg2) / epoch, an
estimate of the SpMM fraction of an epoch (one forward and one backward aggregation per layer).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "results", "raw", os.environ.get("EXP", "G9"))   # EXP=G9F: final campaign (D-198)
OUT = os.path.abspath(os.environ.get("OUT", os.path.join(REPO, "results", "analysis_g9")))
OURS = ["ours_auto", "ours_paper"]
EXT = ["torch_sparse", "dgl", "pyg_sparse", "pyg_scatter"]
SYNTH = ("grid_", "size_", "rmat_", "paper_er_")


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def main() -> None:
    fs = sorted(glob.glob(os.path.join(RAW, "torch_gcn_*.csv")))
    d = pd.concat([pd.read_csv(f).assign(gpu=os.path.basename(f)[10:-4]) for f in fs], ignore_index=True)
    oom = d[d.status == "oom"][["gpu", "graph", "hidden", "backend"]]
    bad = d[(d.status == "ok") & (d.correct != 1)]
    ok = d[(d.status == "ok") & (d.correct == 1)]
    key = ["gpu", "graph", "hidden"]
    piv = {m: ok.pivot_table(index=key, columns="backend", values=c)
           for m, c in (("epoch", "epoch_ms_med"), ("agg", "agg_ms_med"), ("share", "spmm_share"))}
    cells = []
    for idx in piv["epoch"].index:
        r = dict(zip(key, idx))
        for m in ("epoch", "agg"):
            row = piv[m].loc[idx]
            ext = row[[b for b in EXT if b in row.index]].dropna()
            r[f"{m}_best_ext"] = ext.idxmin() if len(ext) else ""
            for o in OURS:
                if o not in row or not np.isfinite(row[o]):
                    continue
                r[f"{m}_{o}_vs_best"] = ext.min() / row[o] if len(ext) else np.nan
                for b in ext.index:
                    r[f"{m}_{o}_vs_{b}"] = ext[b] / row[o]
        sh = piv["share"].loc[idx]
        for b in sh.index:
            r[f"share_{b}"] = sh[b]
        cells.append(r)
    c = pd.DataFrame(cells)
    c["real"] = ~c.graph.str.startswith(SYNTH)
    os.makedirs(OUT, exist_ok=True)
    c.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    def col(m, o, b):
        k = f"{m}_{o}_vs_{b}"
        return c[k] if k in c else pd.Series(dtype=float)

    L = ["# G9: end-to-end GCN (2 layers, 200 epochs) against torch.sparse, DGL and PyG", "",
         f"{len(c)} cells (gpu × graph × hidden); OOM rows {len(oom)}; rows failing the first-epoch check {len(bad)}.",
         "Ratios are baseline ÷ ours (> 1: ours faster), geomean over cells.", ""]
    for m, title in (("epoch", "Per-epoch time"), ("agg", "Aggregation (one A·H)")):
        L += [f"## {title}", "", "| gpu | hidden | cells | auto ÷ best ext | min | max | paper ÷ best ext | "
              + " | ".join(f"auto vs {b}" for b in EXT) + " | best ext (count) |",
              "|" + "---|" * (8 + len(EXT))]
        for (gpu, h), g in list(c.groupby(["gpu", "hidden"])) + [(("all", "all"), c)]:
            vb = g[f"{m}_ours_auto_vs_best"]
            per = [f"{gmean(g[k]):.2f}" if (k := f"{m}_ours_auto_vs_{b}") in g and g[k].notna().any() else "–"
                   for b in EXT]
            cnt = ", ".join(f"{k} {v}" for k, v in g[f"{m}_best_ext"].value_counts().items())
            L.append(f"| {gpu} | {h} | {len(g)} | {gmean(vb):.3f} | {vb.min():.2f} | {vb.max():.2f} | "
                     f"{gmean(g[f'{m}_ours_paper_vs_best']):.3f} | " + " | ".join(per) + f" | {cnt} |")
        L.append("")
    L += ["## Real graphs only (no grid)", ""]
    for m in ("epoch", "agg"):
        g = c[c.real]
        L.append(f"- {m}: auto ÷ best ext {gmean(g[f'{m}_ours_auto_vs_best']):.3f} over {len(g)} cells; "
                 f"auto < best ext in {(g[f'{m}_ours_auto_vs_best'] < 1).sum()} cells")
    L += ["", "## SpMM share of an epoch (median over cells)", "",
          "| gpu | " + " | ".join(OURS + EXT) + " |", "|" + "---|" * (1 + len(OURS + EXT))]
    for gpu, g in c.groupby("gpu"):
        L.append(f"| {gpu} | " + " | ".join(f"{g[f'share_{b}'].median():.2f}" if f"share_{b}" in g else "–"
                                            for b in OURS + EXT) + " |")
    L += ["", "## auto ÷ paper configuration (aggregation; < 1 means the paper CF was faster)", ""]
    for gpu, g in c.groupby("gpu"):
        r = g.agg_ours_auto_vs_best / g.agg_ours_paper_vs_best
        worst = g.assign(r=r).nsmallest(3, "r")
        L.append(f"- {gpu}: geomean {gmean(r):.3f}; worst " + ", ".join(
            f"{w.graph} h{w.hidden} {w.r:.2f}" for w in worst.itertuples()))
    L += ["", "## OOM", "", oom.to_markdown(index=False) if len(oom) else "none", ""]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
