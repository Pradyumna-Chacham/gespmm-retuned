"""CPU roofline on the EPYC 9115 (D-183): our default CPU kernel and MKL against the STREAM-style ceilings.

    .venv/bin/python report/slides/make_cpu_roofline.py

Reads results/raw/STREAM/stream.csv (ceilings) and results/raw/Y7/cpu_*.csv (kernel timings, commit 815b54f),
writes report/slides/fig/cpu_roofline.png and prints the summary numbers used in D-183.
Arithmetic intensity uses compulsory traffic (include/bench_common.hpp ideal_bytes: CSR once, B once, C once),
so it is an upper bound on the real intensity and points sit at or left of their true position.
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
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})
L3_BYTES = 32 << 20  # lscpu on c4 (results/raw/STREAM/env.txt)
SERIES = [("omp:dynamic:64", "ours (default, +pk4)", S1), ("mkl", "MKL", S2)]


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean()))


def main():
    s = pd.read_csv(os.path.join(ROOT, "results/raw/STREAM/stream.csv"))
    s16 = s[(s.threads == 16) & (s.bind == "close")].set_index("kernel")["best"]
    bw, peak = float(s16["triad"]), float(s16["fma_fp32"])

    d = pd.concat(pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(ROOT, "results/raw/Y7/cpu_*.csv")))
    d = d[(d.status == "ok") & d.variant.isin([v for v, _, _ in SERIES])].copy()
    d["bytes"] = d.nnz * 8.0 + (d.M + 1) * 4.0 + d.K * d.N * 4.0 + d.M * d.N * 4.0
    d["ai"] = 2.0 * d.nnz * d.N / d.bytes
    d["roof"] = np.minimum(peak, bw * d.ai)
    d["frac"] = d.gflops / d.roof
    d["big"] = d.bytes > L3_BYTES

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    xs = np.logspace(-1.3, 2.3, 200)
    for ax, big, title in zip(axes, (True, False), ("working set > L3 (32 MB)", "working set fits in L3")):
        ax.plot(xs, np.minimum(peak, bw * xs), color=INK2, lw=2, zorder=2)
        for v, nm, c in SERIES:
            p = d[(d.variant == v) & (d.big == big)]
            ax.scatter(p.ai, p.gflops, s=14, color=c, alpha=0.55, lw=0, label=f"{nm} ({len(p)})", zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(1, peak * 2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("arithmetic intensity, FLOP/byte (compulsory traffic)")
        ax.legend(loc="lower right", fontsize=11, markerscale=2)
    axes[0].text(0.09, bw * 0.09 * 0.33, f"STREAM triad {bw:.0f} GB/s", rotation=33, color=INK2, fontsize=11,
                 bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"), zorder=4)
    axes[0].text(0.07, peak * 1.15, f"FMA peak fp32 {peak / 1000:.2f} TFLOP/s", color=INK2, fontsize=11)
    axes[0].set_ylabel("GFLOP/s (16 threads)")
    fig.suptitle("CPU SpMM: as N grows the roof rises, but large matrices stay at 50–100 GFLOP/s", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", y=1.04)
    fig.text(0.01, -0.05, "Each dot is one (matrix, N), N = 16…512, Y7 run. Ceilings from the STREAM-style run (D-183). "
             "Compulsory traffic: CSR, B and C each moved once.", color=INK2, fontsize=11)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "cpu_roofline.png"), dpi=200, bbox_inches="tight")
    print("wrote report/slides/fig/cpu_roofline.png")

    print(f"bw {bw:.1f} GB/s  peak {peak:.0f} GFLOP/s  ridge {peak / bw:.1f} FLOP/B")
    print("geomean fraction of attainable (achieved / min(peak, bw*AI)):")
    t = d.groupby(["variant", "big", "N"]).frac.apply(gm).unstack("N")
    print(t.round(3).to_string())
    print("max fraction:", d.groupby(["variant", "big"]).frac.max().round(2).to_string())
    print("effective GB/s (compulsory bytes / time), geomean, big only:")
    d["gbps"] = d.bytes / (d.time_ms_med * 1e6)
    print(d[d.big].groupby(["variant", "N"]).gbps.apply(gm).unstack("N").round(1).to_string())


if __name__ == "__main__":
    main()
