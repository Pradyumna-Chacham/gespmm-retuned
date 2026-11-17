"""Slide figures for D-181 / D-182 (why our kernel beats the authors' at the same configuration).

    .venv/bin/python report/slides/make_codegen_figs.py

Reads results/raw/{X1, X13_*, D181}/ and writes report/slides/fig/codegen_*.png (light surface, 16:9-friendly).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report", "slides", "fig")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # validated categorical slots 1-4 (light)
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})
GPUS = [("X13_p4000", "P4000\nPascal"), ("X13_rtx2080super", "2080S\nTuring"), ("X13_a4000", "A4000\nAmpere"),
        ("X13_rtx4060ti16g", "4060 Ti\nAda"), ("X1", "5060 Ti\nBlackwell")]
OURS = {1: "crc_cf1_rpb8_v1_ldg0_sw0", 2: "crc_cf2_rpb8_v1_ldg0_sw0"}


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean()))


def pivot(exp, mats=None):
    d = pd.concat(pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(ROOT, "results/raw", exp, "gpu_*.csv")))
    d = d[(d.status == "ok") & (d.timing_mode == "warm")]
    if mats is not None:
        d = d[d.matrix.isin(mats)]
    return d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join("report/slides/fig", name))


def bars(ax, labels, series, colors, names, ref=1.0):
    x = np.arange(len(labels))
    w = 0.38
    for i, (vals, c, nm) in enumerate(zip(series, colors, names)):
        xs = x + (i - (len(series) - 1) / 2) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=c, label=nm, zorder=2)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=10.5, color=INK2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
    ax.axhline(ref, color=INK2, lw=1.2, ls="--", zorder=3)
    ax.set_xticks(x, labels, fontsize=11.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(max(v) for v in series) * 1.15)


def main():
    mats = set(pivot("X13_rtx4060ti16g").index.get_level_values("matrix"))
    tabs = {e: pivot(e, mats) for e, _ in GPUS}

    # 1. Authors' time / ours at the same configuration, per GPU (20 shared matrices)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, n in zip(axes, (16, 512)):
        s1 = [gm(tabs[e].xs(n, level="N")["legacy1"] / tabs[e].xs(n, level="N")[OURS[1]]) for e, _ in GPUS]
        s2 = [gm(tabs[e].xs(n, level="N")["legacy2"] / tabs[e].xs(n, level="N")[OURS[2]]) for e, _ in GPUS]
        bars(ax, [g for _, g in GPUS], [s1, s2], [S3, S4], ["CF 1", "CF 2"])
        ax.set_title(f"N = {n}", loc="left")
    for ax in axes:
        ax.set_ylim(0, 2.35)
    axes[0].set_ylabel("authors' time ÷ ours, same settings")
    axes[0].legend(loc="upper left")
    fig.suptitle("Same code, same settings: the authors' kernel only falls behind on Blackwell",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", y=1.04)
    fig.text(0.01, -0.04, "Geomean over the 20 matrices every GPU ran. Above the dashed line = authors' kernel slower. "
             "Same binary (commit c2f025a) on every GPU.", color=INK2, fontsize=11)
    save(fig, "codegen_cross_gpu.png")

    # 2. CRC vs naive, authors' code and ours, per GPU, N = 512
    fig, ax = plt.subplots(figsize=(10, 4.6))
    n = 512
    a = [gm(tabs[e].xs(n, level="N")["legacy1"] / tabs[e].xs(n, level="N")["legacy0"]) for e, _ in GPUS]
    o = [gm(tabs[e].xs(n, level="N")[OURS[1]] / tabs[e].xs(n, level="N")["naive_cf1_rpb8"]) for e, _ in GPUS]
    bars(ax, [g for _, g in GPUS], [a, o], [S2, S1], ["authors' code", "our code"])
    ax.set_ylabel("CRC time ÷ naive time (CF 1)")
    ax.legend(loc="upper left")
    fig.suptitle("“CRC fails on Blackwell” holds only for the authors' compiled code", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", y=1.04)
    ax.set_title("N = 512", loc="left")
    fig.text(0.01, -0.04, "Below the dashed line = CRC faster than naive. 20 shared matrices, geomean.", color=INK2, fontsize=11)
    save(fig, "codegen_crc_vs_naive.png")

    # 3. One-change-at-a-time ablation on the 5060 Ti (D-181)
    d = pd.read_csv(os.path.join(ROOT, "results/raw/D181/ablation.csv"))
    p = d.pivot_table(index=["matrix", "N"], columns="variant", values="ms_median")
    ns = sorted(p.index.get_level_values("N").unique())
    r = lambda v, cf: [gm(p.xs(k, level="N")[v] / p.xs(k, level="N")[f"O{cf}"]) for k in ns]  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    panels = [
        (1, [("L1", "as published", S1, "o"), ("L1_trip", "+ simple loop bound", S2, "s")]),
        (2, [("L2", "as published", S1, "o"), ("L2_trip", "+ simple loop bound", S2, "s"),
             ("L2_trip_full", "+ fast path for every full block", S3, "^"),
             ("L2_trip_full_unswitch", "+ bounds test once per tile", S4, "D")]),
    ]
    for ax, (cf, vs) in zip(axes, panels):
        for v, nm, c, m in vs:
            y = r(v, cf)
            ax.plot(range(len(ns)), y, color=c, lw=2, marker=m, ms=8, label=nm, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.axhline(1.0, color=INK2, lw=1.2, ls="--", zorder=2)
        ax.set_xticks(range(len(ns)), [str(k) for k in ns])
        ax.set_xlabel("N (feature width)")
        ax.set_title(f"CF {cf}", loc="left")
        ax.legend(loc="upper right", fontsize=11)
    axes[0].set_ylabel("authors' time ÷ ours (5060 Ti)")
    fig.suptitle("Three source lines account for the whole gap", x=0.01, ha="left", fontsize=16, fontweight="bold", y=1.04)
    fig.text(0.01, -0.04, "Each line adds one change to a copy of the authors' kernel. 8 matrices, median of 30 runs; "
             "outputs bit-identical to ours.", color=INK2, fontsize=11)
    save(fig, "codegen_ablation.png")


if __name__ == "__main__":
    main()
