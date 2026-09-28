"""Every figure and table of the analysis. Each function returns a Finding with a one-line,
data-derived statement, or a skip reason when its inputs are missing."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import derive, stats
from .plots import CPU, CUSPARSE, EXTRA, INK2, OURS, PAPER, SEQ, FigureWriter, plt, short


@dataclass
class Finding:
    id: str
    title: str
    text: str = ""
    files: list = field(default_factory=list)
    skipped: str = ""


def _fmt_ci(g, lo, hi):
    if not np.isfinite(g):
        return "–"
    return f"{g:.2f}× [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else f"{g:.2f}×"


# ------------------------------------------------------------------ reproduction
def f1_gflops(gt: pd.DataFrame, feats, fw: FigureWriter) -> Finding:
    f = Finding("F1", "GFLOPS per matrix: authors' CF 2 vs ours tuned vs best cuSPARSE")
    Ns = [n for n in (128, 256, 512) if (gt["N"] == n).any()]
    if not Ns or "t_tuned" not in gt:
        f.skipped = "no GPU data at N = 128/256/512"
        return f
    order = feats.loc[feats.index.intersection(gt["matrix"].unique())].sort_values("mean_deg").index.tolist()
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.2 * len(Ns), 0.28 * len(order) + 1.4), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(order))
    for ax, n in zip(axes, Ns):
        d = gt[gt["N"] == n].set_index("matrix").reindex(order)
        h = 0.26
        ax.barh(y - h, d.get("gflops_legacy2"), h, color=PAPER, label="authors' kernel, CF 2")
        ax.barh(y, d.get("gflops_tuned"), h, color=OURS, label="ours, tuned")
        ax.barh(y + h, d.get("gflops_cusparse_best"), h, color=CUSPARSE, label="best cuSPARSE")
        ax.set_title(f"N = {n}")
        ax.set_xlabel("GFLOPS")
        ax.set_yticks(y, [short(m, 18) for m in order])
        ax.invert_yaxis()
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5 * len(Ns), 1.06), ncol=3)
    data = gt[gt["N"].isin(Ns)][["matrix", "N", "gflops_legacy2", "gflops_tuned", "gflops_cusparse_best"]]
    f.files.append(fw.save(fig, "F1_gflops_per_matrix", data))
    d = gt[gt["N"] == Ns[-1]]
    wins = int((d["sp_tuned_vs_cusparse"] > 1).sum())
    f.text = (f"At N = {Ns[-1]}, the tuned kernel beats the best cuSPARSE algorithm on {wins} of {len(d)} matrices "
              f"(sorted by mean degree, top = sparsest).")
    return f


def t1_speedups(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T1", "Geometric-mean speedups by N (Table VII analogue)")
    if gt.empty:
        f.skipped = "no GPU data"
        return f
    rows = []
    for n, d in gt.groupby("N"):
        r = {"N": int(n), "matrices": int(d["matrix"].nunique())}
        for key, col in (("tuned_vs_cusparse_best", "sp_tuned_vs_cusparse"),
                         ("authors_cf2_vs_cusparse_best", "sp_legacy2_vs_cusparse"),
                         ("tuned_vs_authors_cf2", "sp_tuned_vs_legacy2"),
                         ("tuned_vs_ours_paper_cfg", "sp_tuned_vs_paper"),
                         ("ours_vs_authors_same_cfg", "sp_ours_vs_legacy_same_cfg")):
            g, lo, hi = stats.geomean_ci(d[col]) if col in d else (np.nan,) * 3
            r[key], r[key + "_lo"], r[key + "_hi"] = g, lo, hi
        # win / tie / loss of tuned vs best cuSPARSE, with a noise-aware tie band
        w = t = l = 0
        for _, x in d.iterrows():
            s = x.get("sp_tuned_vs_cusparse", np.nan)
            if not np.isfinite(s):
                continue
            band = stats.tie_threshold(x.get("cv_tuned", np.nan), x.get("cv_cusparse", np.nan))
            w, t, l = (w + 1, t, l) if s > 1 + band else (w, t, l + 1) if s < 1 - band else (w, t + 1, l)
        r["win_tie_loss"] = f"{w}/{t}/{l}"
        r["wilcoxon_p"] = stats.wilcoxon_p(d.get("t_tuned"), d.get("t_cusparse_best"))
        rows.append(r)
    t = pd.DataFrame(rows)
    show = t[["N", "matrices"]].copy()
    for key, label in (("tuned_vs_cusparse_best", "tuned / cuSPARSE-best"), ("authors_cf2_vs_cusparse_best", "authors CF2 / cuSPARSE-best"),
                       ("tuned_vs_authors_cf2", "tuned / authors CF2"), ("ours_vs_authors_same_cfg", "ours / authors, same cfg")):
        show[label] = [_fmt_ci(a, b, c) for a, b, c in zip(t[key], t[key + "_lo"], t[key + "_hi"])]
    show["W/T/L vs cuSPARSE"] = t["win_tie_loss"]
    show["Wilcoxon p"] = t["wilcoxon_p"].map(lambda p: f"{p:.3g}" if np.isfinite(p) else "–")
    fw.table(t, "T1_speedups_raw")
    f.files.append(fw.table(show, "T1_speedups", caption="Geomean speedups with 95% bootstrap CIs over matrices"))
    last = t.iloc[-1]
    f.text = (f"At N = {int(last['N'])}: tuned vs best cuSPARSE {_fmt_ci(last['tuned_vs_cusparse_best'], last['tuned_vs_cusparse_best_lo'], last['tuned_vs_cusparse_best_hi'])}; "
              f"the authors' CF 2 kernel vs best cuSPARSE {_fmt_ci(last['authors_cf2_vs_cusparse_best'], last['authors_cf2_vs_cusparse_best_lo'], last['authors_cf2_vs_cusparse_best_hi'])} "
              f"(paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L {last['win_tie_loss']}.")
    f.table = show
    return f


def f4_legacy_vs_ours(g: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F4", "Same algorithm, same settings: authors' code vs our implementation")
    pairs = [("legacy0", derive.NAIVE_OURS, "Alg. 1")] + [(derive.LEGACY_BY_CF[cf], derive.PAPER_OURS_BY_CF[cf], f"CF {cf}") for cf in (1, 2, 4, 8)]
    rows = []
    for lv, ov, lab in pairs:
        a = g[g["variant"] == lv][["matrix", "N", "gflops"]]
        b = g[g["variant"] == ov][["matrix", "N", "gflops"]]
        m = a.merge(b, on=["matrix", "N"], suffixes=("_authors", "_ours"))
        m["config"] = lab
        rows.append(m)
    d = pd.concat(rows) if rows else pd.DataFrame()
    if d.empty:
        f.skipped = "no paired legacy/ours rows"
        return f
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.3 * len(pairs), 2.6), sharex=True, sharey=True)
    lim = [0, np.nanmax(d[["gflops_authors", "gflops_ours"]].values) * 1.05]
    parts = []
    for ax, (_, _, lab) in zip(axes, pairs):
        s = d[d["config"] == lab]
        ax.plot(lim, lim, color=INK2, lw=1, ls="--")
        ax.scatter(s["gflops_authors"], s["gflops_ours"], s=14, color=OURS, edgecolor="white", linewidth=0.5)
        gm = stats.geomean(s["gflops_ours"] / s["gflops_authors"])
        ax.set_title(f"{lab}: ours {gm:.2f}×")
        ax.set_xlabel("authors (GFLOPS)")
        parts.append(f"{lab} {gm:.2f}×")
    axes[0].set_ylabel("ours (GFLOPS)")
    for ax in axes:
        ax.set_xlim(lim)
        ax.set_ylim(lim)
    f.files.append(fw.save(fig, "F4_authors_vs_ours_same_config", d))
    f.text = "Geomean of ours ÷ authors at identical settings (all N): " + ", ".join(parts) + ". Differences are implementation, not algorithm."
    return f


# ------------------------------------------------------------------ hypotheses
def f5_h1(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F5", "H1: does CRC pay off only for long rows?")
    d = gt.dropna(subset=["sp_crc_vs_naive"])
    if d.empty or "tile_fill" not in d:
        f.skipped = "needs naive and CRC (CF 1) rows plus tile_fill"
        return f
    Ns = [n for n in (32, 128, 512) if (d["N"] == n).any()] or sorted(d["N"].unique())[-1:]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    marks = {32: "o", 128: "s", 512: "^"}
    texts = []
    for n in Ns:
        s = d[d["N"] == n]
        axes[0].scatter(s["mean_deg"], s["sp_crc_vs_naive"], s=18, marker=marks.get(n, "o"), color=OURS,
                        alpha=0.35 + 0.2 * Ns.index(n), label=f"N = {n}", edgecolor="white", linewidth=0.5)
        axes[1].scatter(s["tile_fill"], s["sp_crc_vs_naive"], s=18, marker=marks.get(n, "o"), color=OURS,
                        alpha=0.35 + 0.2 * Ns.index(n), edgecolor="white", linewidth=0.5)
        rho, p, k = stats.spearman(s["tile_fill"], s["sp_crc_vs_naive"])
        texts.append(f"N={n}: ρ={rho:.2f} (p={p:.2g}, n={k})")
    for ax in axes:
        ax.axhline(1, color=INK2, lw=1, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("mean nonzeros per row")
    axes[1].set_xlabel("CRC tile fill (nnz ÷ 32·tiles)")
    axes[0].set_ylabel("CRC ÷ naive speedup")
    axes[0].legend()
    f.files.append(fw.save(fig, "F5_H1_crc_vs_degree", d[["matrix", "N", "mean_deg", "tile_fill", "sp_crc_vs_naive"]]))
    f.text = "Spearman rank correlation of CRC's speedup with tile fill: " + "; ".join(texts) + ". H1 predicts ρ > 0.8."
    return f


def f6_h2(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F6", "H2: best coarsening factor over the density × skew grid")
    d = gt[gt["matrix"].str.startswith("grid_")].copy()
    if d.empty or "tuned_cf" not in d:
        f.skipped = "no grid matrices tuned"
        return f
    d["d"] = d["matrix"].str.extract(r"grid_d(\d+)_")[0].astype(int)
    d["c"] = d["matrix"].str.extract(r"_cov([\d.]+)$")[0].astype(float)
    best_cf = {}
    for cf in (1, 2, 4, 8):
        col = f"t_best_cf{cf}"
        if col in d:
            best_cf[cf] = d[col]
    d["gain_vs_cf1"] = d["t_best_cf1"] / d["t_tuned_nosw"] if "t_tuned_nosw" in d else np.nan
    Ns = [n for n in (128, 512) if (d["N"] == n).any()]
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.4 * len(Ns), 2.9))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, Ns):
        piv = d[d["N"] == n].pivot_table(index="d", columns="c", values="tuned_cf")
        im = ax.imshow(np.log2(piv.values.astype(float)), cmap=SEQ, vmin=-0.5, vmax=3.5, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=8, color="white" if v >= 4 else "black")
        ax.set_title(f"best CF, N = {n}")
        ax.set_xlabel("CoV of row lengths (skew)")
        ax.set_ylabel("mean degree")
        ax.grid(False)
    f.files.append(fw.save(fig, "F6_H2_best_cf_heatmap", d[["matrix", "N", "d", "c", "tuned_cf", "gain_vs_cf1"]]))
    cells = d[d["N"] == Ns[-1]]
    f.text = (f"{cells['matrix'].nunique()} of 30 grid cells measured. At N = {Ns[-1]} the best CF is "
              + ", ".join(f"{int(k)} in {v} cells" for k, v in cells["tuned_cf"].value_counts().sort_index().items())
              + ". H2 predicts the best CF falls as skew rises.")
    return f


def f7_h3(gt: pd.DataFrame, ct: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F7", "H3: is the skew penalty specific to the GPU?")
    if gt.empty:
        f.skipped = "no GPU data"
        return f
    n = 512 if (gt["N"] == 512).any() else gt["N"].max()
    g = gt[gt["N"] == n][["matrix", "cov", "t_tuned", "t_tuned_nosw", "t_tuned_sw", "t_cusparse_best", "nnz"]].copy()
    if not ct.empty:
        g = g.merge(ct[ct["N"] == n][["matrix", "t_dynamic", "t_static", "t_cpu_best", "imb_static", "imb_dynamic"]], on="matrix", how="left")
    fl = lambda t: 2 * g["nnz"] * n / (t * 1e6)  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    ax = axes[0]
    ax.scatter(g["cov"], g["t_cusparse_best"] / g["t_tuned"], s=20, color=OURS, edgecolor="white", linewidth=0.5, label="GPU tuned ÷ cuSPARSE-best")
    if "t_cpu_best" in g:
        ax.scatter(g["cov"], g["t_cpu_best"] / g["t_tuned"], s=20, color=CPU, marker="s", edgecolor="white", linewidth=0.5, label="GPU tuned ÷ CPU best")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("CoV of row lengths")
    ax.set_ylabel("speedup of our GPU kernel")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1)
    worst = g.loc[(g["t_cusparse_best"] / g["t_tuned"]).idxmin()]
    ax.annotate(short(worst["matrix"], 14), (worst["cov"], worst["t_cusparse_best"] / worst["t_tuned"]), fontsize=7,
                xytext=(-8, 10), textcoords="offset points", ha="right", color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax = axes[1]
    if "imb_static" in g:
        ax.scatter(g["cov"], g["imb_static"], s=20, color=CPU, marker="s", edgecolor="white", linewidth=0.5, label="CPU static")
        ax.scatter(g["cov"], g["imb_dynamic"], s=20, color=PAPER, marker="D", edgecolor="white", linewidth=0.5, label="CPU dynamic,64")
    ax.set_xscale("log")
    ax.set_xlabel("CoV of row lengths")
    ax.set_ylabel("thread imbalance (max ÷ mean)")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    f.files.append(fw.save(fig, "F7_H3_skew", g))
    rho, p, k = stats.spearman(g["cov"], g["t_cusparse_best"] / g["t_tuned"])
    sw = g.dropna(subset=["t_tuned_sw"])
    swtxt = f"; swizzle is the best choice on {int((sw['t_tuned_sw'] <= sw['t_tuned_nosw']).sum())} of {len(sw)} matrices" if len(sw) else ""
    f.text = (f"At N = {n}, the GPU's advantage over cuSPARSE vs skew: Spearman ρ = {rho:.2f} (n = {k}). "
              f"Lowest: {worst['matrix']} (CoV {worst['cov']:.1f}) at {worst['t_cusparse_best'] / worst['t_tuned']:.2f}×{swtxt}.")
    return f


def f8_h4(gt: pd.DataFrame, ct: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F8", "H4: does the CPU close the gap at small N?")
    if ct.empty or gt.empty:
        f.skipped = "needs both CPU and GPU rows"
        return f
    d = gt[["matrix", "N", "t_tuned"]].merge(ct[["matrix", "N", "t_cpu_best"]], on=["matrix", "N"]).dropna()
    if d.empty:
        f.skipped = "no matching CPU/GPU (matrix, N)"
        return f
    d["gpu_speedup"] = d["t_cpu_best"] / d["t_tuned"]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for _, s in d.groupby("matrix"):
        s = s.sort_values("N")
        ax.plot(s["N"], s["gpu_speedup"], color=OURS, alpha=0.25, lw=1)
    gm = d.groupby("N")["gpu_speedup"].apply(stats.geomean)
    ax.plot(gm.index, gm.values, color=OURS, lw=2.5, marker="o", label="geomean")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_xlabel("N (feature width)")
    ax.set_ylabel("GPU speedup over best CPU")
    ax.legend()
    f.files.append(fw.save(fig, "F8_H4_gpu_vs_cpu_by_N", d))
    rho, p, k = stats.spearman(d["N"], d["gpu_speedup"])
    f.text = (f"Geomean GPU speedup over the best CPU variant: " + ", ".join(f"N={int(n)}: {v:.1f}×" for n, v in gm.items())
              + f". Spearman ρ(N, speedup) = {rho:.2f}; H4 predicts the ratio grows with N.")
    return f


# ------------------------------------------------------------------ tuning, ablations, scaling
def f11_tuning(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F11", "How much does per-matrix tuning buy over the paper's fixed settings?")
    d = gt.dropna(subset=["sp_tuned_vs_paper"])
    if d.empty:
        f.skipped = "needs paper-config and tuned rows"
        return f
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for n, s in d.groupby("N"):
        v = np.sort(s["sp_tuned_vs_paper"].values)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", lw=1.5,
                color=OURS, alpha=0.3 + 0.7 * (np.log2(n) - 4) / 5, label=f"N={int(n)}")
    ax.set_xlabel("tuned ÷ paper settings (speedup)")
    ax.set_ylabel("share of matrices")
    ax.legend(fontsize=7, ncol=2)
    f.files.append(fw.save(fig, "F11_tuning_gain_ecdf", d[["matrix", "N", "sp_tuned_vs_paper", "tuned"]]))
    g, lo, hi = stats.geomean_ci(d["sp_tuned_vs_paper"])
    f.text = f"Tuning gains {_fmt_ci(g, lo, hi)} over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max {d['sp_tuned_vs_paper'].max():.2f}×."
    return f


def f12_ablations(g: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F12", "Ablations at N = 512: vector width, read-only path, row swizzle")
    n = 512
    d = gt[gt["N"] == n].copy()
    if d.empty:
        f.skipped = "no N = 512 data"
        return f
    d["vec_gain"] = d["t_best_vec1"] / d["t_tuned_nosw"]
    d["swizzle_gain"] = d["t_tuned_nosw"] / d["t_tuned_sw"]
    ldg = []
    gp = g[(g["N"] == n) & (g["kernel"] == "crc") & (g["swizzle"] != 1)]
    for m, s in gp.groupby("matrix"):
        best = s.loc[s["t"].idxmin()]
        mm = derive.CRC_RE.match(best["variant"])
        if not mm:
            continue
        flipped = f"crc_cf{mm[1]}_rpb{mm[2]}_v{mm[3]}_ldg{1 - int(mm[4])}_sw0"
        other = s[s["variant"] == flipped]
        if len(other):
            on = best["t"] if best["ldg"] == 1 else other["t"].iloc[0]
            off = other["t"].iloc[0] if best["ldg"] == 1 else best["t"]
            ldg.append({"matrix": m, "ldg_gain": off / on})
    d = d.merge(pd.DataFrame(ldg), on="matrix", how="left") if ldg else d.assign(ldg_gain=np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.24 * len(d) + 1.3), sharey=True)
    order = d.sort_values("vec_gain")["matrix"].tolist()
    y = np.arange(len(order))
    for ax, col, color, title in zip(axes, ["vec_gain", "ldg_gain", "swizzle_gain"], [OURS, PAPER, EXTRA],
                                     ["best VEC > 1 ÷ VEC 1", "LDG on ÷ off", "swizzle ÷ no swizzle"]):
        v = d.set_index("matrix").reindex(order)[col]
        ax.scatter(v, y, color=color, s=16, zorder=3)
        ax.axvline(1, color=INK2, lw=1, ls="--")
        ax.set_title(title)
        ax.set_yticks(y, [short(m, 16) for m in order])
        ax.set_xlabel("speedup")
    f.files.append(fw.save(fig, "F12_ablations", d[["matrix", "vec_gain", "ldg_gain", "swizzle_gain"]]))
    f.text = (f"Geomean at N = 512: vector loads {stats.geomean(d['vec_gain']):.3f}×, read-only path {stats.geomean(d['ldg_gain']):.3f}×, "
              f"row swizzle {stats.geomean(d['swizzle_gain']):.3f}× (swizzle only re-runs each matrix's 3 fastest configs).")
    return f


def f9_cpu_scaling(df: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F9", "CPU strong scaling (course-required scaling plot)")
    c = derive.pooled(df, "cpu", "wall")
    c = c[c["variant"].isin(["omp:dynamic:64", "omp:static:0"])]
    sweep = c.groupby(["matrix", "N"])["threads"].nunique()
    sweep = sweep[sweep >= 4]
    if sweep.empty:
        f.skipped = "needs a thread sweep (X8)"
        return f
    keep = set(sweep.index)
    c = c[[(m, n) in keep for m, n in zip(c["matrix"], c["N"])]]
    mats = sorted({m for m, _ in keep})
    if not mats:
        f.skipped = "needs a thread sweep (X8)"
        return f
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    rows, texts = [], []
    for i, m in enumerate(mats):
        s = c[(c["matrix"] == m) & (c["variant"] == "omp:dynamic:64")].sort_values("threads")
        s = s[s["N"] == s["N"].max()]
        t1 = s[s["threads"] == 1]["t"]
        if t1.empty:
            continue
        sp = t1.iloc[0] / s["t"]
        sfrac = stats.amdahl_fit(s["threads"], sp)
        ax.plot(s["threads"], sp, marker="osD^v"[i % 5], color=OURS, alpha=1 - 0.15 * i, lw=1.4, ms=5,
                label=f"{short(m, 18)} ({sp.iloc[-1]:.1f}×)")
        texts.append(f"{m} {sp.iloc[-1]:.1f}× (s={sfrac:.3f})")
        rows.append(s.assign(speedup=sp.values, serial_fraction=sfrac))
    p = np.array([1, 2, 4, 8, 16])
    ax.plot(p, p, color=INK2, ls="--", lw=1, label="ideal")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup over 1 thread")
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xlim(0.85, 19)
    f.files.append(fw.save(fig, "F9_cpu_strong_scaling", pd.concat(rows)))
    ns = sorted({n for _, n in keep})
    f.text = f"N = {', '.join(str(int(n)) for n in ns)}, omp dynamic 64. Speedup at 16 threads (Amdahl serial fraction s): " + "; ".join(texts) + "."
    return f


def f10_size(gt: pd.DataFrame, ct: pd.DataFrame, feats, fw: FigureWriter) -> Finding:
    f = Finding("F10", "Problem-size scaling (d = 16, CoV = 1)")
    names = ["size_m14_d16_cov1", "size_m16_d16_cov1", "grid_d16_cov1", "size_m20_d16_cov1"]
    d = gt[gt["matrix"].isin(names)].copy()
    if d["matrix"].nunique() < 2:
        f.skipped = "needs at least two size-sweep matrices"
        return f
    d["M"] = d["matrix"].map(feats["M"])
    if not ct.empty:
        d = d.merge(ct[["matrix", "N", "t_cpu_best"]], on=["matrix", "N"], how="left")
        d["gflops_cpu"] = 2 * d["nnz"] * d["N"] / (d["t_cpu_best"] * 1e6)
    n = 512 if (d["N"] == 512).any() else d["N"].max()
    s = d[d["N"] == n].sort_values("M")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for col, color, lab in (("gflops_tuned", OURS, "ours, tuned"), ("gflops_legacy2", PAPER, "authors CF 2"),
                            ("gflops_cusparse_best", CUSPARSE, "best cuSPARSE"), ("gflops_cpu", CPU, "best CPU")):
        if col in s:
            ax.plot(s["M"], s[col], marker="o", color=color, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("rows M")
    ax.set_ylabel(f"GFLOPS (N = {n})")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F10_size_scaling", s))
    f.text = f"At N = {n}, tuned GFLOPS from M = {int(s['M'].iloc[0])} to {int(s['M'].iloc[-1])}: " + " → ".join(f"{v:.0f}" for v in s["gflops_tuned"]) + "."
    return f


def t3_cpu(ct: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T3", "CPU variants at N = 512, 16 threads")
    d = ct[ct["N"] == 512].copy() if not ct.empty else ct
    if d.empty:
        f.skipped = "no CPU rows at N = 512"
        return f
    for c in ("serial", "static", "dynamic", "guided", "mkl", "blocked_best", "simd256", "simd0", "omp_best", "cpu_best"):
        d[f"gf_{c}"] = 2 * d["nnz"] * 512 / (d[f"t_{c}"] * 1e6)
    d["speedup_16t"] = d["t_serial"] / d["t_omp_best"]
    cols = ["matrix", "gf_serial", "gf_static", "gf_dynamic", "gf_guided", "gf_blocked_best", "gf_simd256", "gf_simd0",
            "gf_mkl", "imb_static", "imb_dynamic", "speedup_16t"]
    f.files.append(fw.table(d[cols].sort_values("matrix"), "T3_cpu_variants", caption="CPU GFLOPS by variant, N = 512"))
    f.text = (f"16-thread speedup over serial: geomean {stats.geomean(d['speedup_16t']):.1f}×. MKL vs best OpenMP: "
              f"{stats.geomean(d['t_omp_best'] / d['t_mkl']):.2f}×. Blocking vs row-parallel: {stats.geomean(d['t_dynamic'] / d['t_blocked_best']):.2f}×. "
              f"AVX2 and scalar vs AVX-512: {stats.geomean(d['t_dynamic'] / d['t_simd256']):.2f}× / {stats.geomean(d['t_dynamic'] / d['t_simd0']):.2f}×.")
    return f


def f17_noise(df: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F17", "Measurement noise: trial-to-trial coefficient of variation")
    d = df[df["valid"]]
    if d.empty:
        f.skipped = "no rows"
        return f
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    bins = np.logspace(-4, -0.5, 30)
    for backend, color in (("gpu", OURS), ("cpu", CPU)):
        v = d[d["backend"] == backend]["time_ms_cv"].dropna().clip(lower=1e-4)
        if len(v):
            ax.hist(v, bins=bins, color=color, alpha=0.75, label=f"{backend.upper()} (median {v.median() * 100:.2f}%)")
    ax.axvline(0.05, color=INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("CV of per-trial times")
    ax.set_ylabel("measurements")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F17_noise", d[["exp", "backend", "matrix", "N", "variant", "time_ms_cv"]]))
    noisy = d[d["time_ms_cv"] > 0.05]
    f.text = f"{len(noisy)} of {len(d)} measurements have CV > 5% (flagged for re-runs); GPU median CV {d[d['backend'] == 'gpu']['time_ms_cv'].median() * 100:.2f}%."
    f.noisy = noisy
    return f


# ------------------------------------------------------------------ timing modes, energy, resources
L2_BYTES = 32 * 2**20  # RTX 5060 Ti


def _modes(df: pd.DataFrame) -> pd.DataFrame:
    """Warm, cold and graph times of the same (matrix, N, variant), side by side."""
    parts = []
    for mode in ("warm", "cold", "graph"):
        p = derive.pooled(df, "gpu", mode)
        if not p.empty:
            parts.append(p[["matrix", "N", "variant", "t"]].rename(columns={"t": f"t_{mode}"}))
    if len(parts) < 2:
        return pd.DataFrame()
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["matrix", "N", "variant"], how="outer")
    return out


def _role(v: str, best: dict, key) -> str:
    if v == best.get(key):
        return "ours, best"
    if v == "legacy2":
        return "authors CF 2"
    if v == derive.PAPER_OURS:
        return "ours, paper settings"
    return "cuSPARSE" if v.startswith("cusparse") else ""


def f18_l2_cliff(df: pd.DataFrame, gt: pd.DataFrame, feats, fw: FigureWriter) -> Finding:
    f = Finding("F18", "L2 cliff: how much of the warm-cache speed survives a cold L2?")
    m = _modes(df)
    if m.empty or "t_cold" not in m or m["t_cold"].notna().sum() == 0:
        f.skipped = "no cold-L2 rows (X4)"
        return f
    d = m.dropna(subset=["t_warm", "t_cold"]).copy()
    d["K"] = d["matrix"].map(feats["K"])
    d["b_over_l2"] = d["K"] * d["N"] * 4.0 / L2_BYTES   # dense input B vs the 32 MB L2
    d["cold_over_warm"] = d["t_cold"] / d["t_warm"]
    best = gt.set_index(["matrix", "N"])["tuned"].to_dict() if "tuned" in gt else {}
    d["role"] = [_role(v, best, (mm, n)) for v, mm, n in zip(d["variant"], d["matrix"], d["N"])]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for role, color in (("cuSPARSE", CUSPARSE), ("authors CF 2", PAPER), ("ours, best", OURS)):
        s = d[d["role"] == role]
        if len(s):
            ax.scatter(s["b_over_l2"], s["cold_over_warm"], s=10, color=color, alpha=0.6, label=role, edgecolors="none")
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("size of B ÷ L2 (32 MB)")
    ax.set_ylabel("cold ÷ warm time")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F18_l2_cliff", d))
    fits = d[d["b_over_l2"] < 1]["cold_over_warm"]
    big = d[d["b_over_l2"] > 4]["cold_over_warm"]
    # does the headline (ours best vs best cuSPARSE) change when every call starts cold?
    t = d.pivot_table(index=["matrix", "N"], columns="role", values=["t_warm", "t_cold"], aggfunc="min")
    sp = ""
    if ("t_cold", "ours, best") in t and ("t_cold", "cuSPARSE") in t:
        w = (t[("t_warm", "cuSPARSE")] / t[("t_warm", "ours, best")]).dropna()
        c = (t[("t_cold", "cuSPARSE")] / t[("t_cold", "ours, best")]).dropna()
        gw, gc = stats.geomean(w), stats.geomean(c)
        sp = f" Ours-best vs best cuSPARSE: {gw:.2f}× warm, {gc:.2f}× cold."
        f.table = pd.DataFrame({"warm": w, "cold": c}).reset_index()
    f.text = (f"When B fits in L2 a cold start costs {stats.geomean(fits):.2f}× (geomean, {len(fits)} calls); "
              f"when B is > 4× L2 {stats.geomean(big) if len(big) else float('nan'):.2f}× ({len(big)} calls).{sp}")
    return f


def f19_launch(df: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F19", "Launch overhead: stream launches vs a CUDA graph")
    m = _modes(df)
    if m.empty or "t_graph" not in m or m["t_graph"].notna().sum() == 0:
        f.skipped = "no CUDA-graph rows (X4)"
        return f
    d = m.dropna(subset=["t_warm", "t_graph"]).copy()
    d["overhead_us"] = (d["t_warm"] - d["t_graph"]) * 1e3
    d["share"] = d["overhead_us"] / (d["t_warm"] * 1e3)
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.scatter(d["t_graph"] * 1e3, d["share"] * 100, s=8, color=OURS, alpha=0.5, edgecolors="none")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("kernel time in a graph (µs)")
    ax.set_ylabel("stream-launch overhead (% of time)")
    f.files.append(fw.save(fig, "F19_launch_overhead", d))
    small = d[d["t_graph"] < 0.02]
    f.text = (f"Back-to-back stream launches cost {d['overhead_us'].median():.2f} µs more per call than graph replay "
              f"(median over {len(d)} calls); for kernels under 20 µs that is {small['share'].median() * 100 if len(small) else float('nan'):.1f}% "
              f"of the time ({len(small)} calls).")
    return f


def f20_energy(df: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F20", "Energy efficiency (GFLOP per joule) by implementation")
    g = derive.pooled(df, "gpu", "warm")
    g = g[g["gflops_per_w"].notna()] if "gflops_per_w" in g else g.iloc[0:0]
    if g.empty:
        f.skipped = "no energy measurements (X1/X4 with --energy-ms)"
        return f
    best = gt.set_index(["matrix", "N"])["tuned"].to_dict() if "tuned" in gt else {}
    g["role"] = [_role(v, best, (m, n)) for v, m, n in zip(g["variant"], g["matrix"], g["N"])]
    g = g[g["role"] != ""]
    per = g.groupby(["matrix", "N", "role"])["gflops_per_w"].max().unstack("role")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for role, color in (("ours, best", OURS), ("authors CF 2", PAPER), ("cuSPARSE", CUSPARSE)):
        if role in per:
            gm = per[role].groupby(level="N").apply(stats.geomean)
            ax.plot(gm.index, gm.values, marker="o", color=color, label=role)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (feature width)")
    ax.set_ylabel("GFLOP / J (geomean)")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F20_energy", per.reset_index()))
    txt = []
    if "ours, best" in per and "cuSPARSE" in per:
        r = (per["ours, best"] / per["cuSPARSE"]).dropna()
        txt.append(f"ours-best vs best cuSPARSE: {stats.geomean(r):.2f}× the work per joule ({len(r)} (matrix, N))")
    pw = g["power_w"].dropna()
    clk = g["sm_clock"].dropna()
    txt.append(f"board power {pw.median():.0f} W median (max {pw.max():.0f}), SM clock {clk.median():.0f} MHz median (min {clk.min():.0f})")
    th = df[(df["backend"] == "gpu") & df["throttle_reasons"].fillna(0).astype("int64").apply(lambda x: bool(x & 0xEC))]
    txt.append(f"{len(th)} GPU rows saw a power/thermal slowdown reason")
    f.text = "; ".join(txt) + "."
    return f


def t6_resources(df: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T6", "Registers, occupancy and waves per kernel configuration")
    d = df[df["valid"] & (df["backend"] == "gpu") & df["regs_per_thread"].notna()] if "regs_per_thread" in df else df.iloc[0:0]
    if d.empty:
        f.skipped = "no resource columns (bench_gpu before I-3)"
        return f
    d = d[d["kernel"].isin(["crc", "naive", "legacy_crc", "legacy_naive"])]
    t = d.groupby(["kernel", "cf", "rpb", "vec"], as_index=False).agg(
        regs=("regs_per_thread", "median"), smem_b=("smem_static_b", "median"), blocks_per_sm=("blocks_per_sm", "median"),
        occupancy=("occ_theoretical", "median"), rows=("variant", "size"))
    f.files.append(fw.table(t, "T6_resources", caption="Per-configuration resources (cudaFuncGetAttributes + occupancy API)"))
    txt = f"{len(t)} configurations: registers {int(t['regs'].min())}–{int(t['regs'].max())} per thread, theoretical occupancy {t['occupancy'].min():.2f}–{t['occupancy'].max():.2f}."
    if "tuned" in gt:
        occ = d.drop_duplicates("variant").set_index("variant")["occ_theoretical"]
        o = gt["tuned"].map(occ).dropna()
        if len(o):
            low = (o < 0.75).mean()
            txt += (f" The per-(matrix, N) winners run at {o.median():.2f} median theoretical occupancy "
                    f"({low * 100:.0f}% of them below 0.75" + ("; maximum occupancy is usually not what wins)." if low > 0.5 else ")."))
    f.text = txt
    return f


# ------------------------------------------------------------------ Nsight Compute
def t2_ncu(nc: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T2", "Nsight Compute counters (Tables V/VI analogue)")
    if nc.empty:
        f.skipped = "no ncu CSVs yet (X6)"
        return f
    d = nc[nc["mode"] == "counters"].copy()
    keep = {"legacy0": "authors Alg.1", "legacy1": "authors CRC", "legacy2": "authors CF2", "legacy3": "authors CF4", "legacy4": "authors CF8",
            derive.NAIVE_OURS: "ours Alg.1", derive.PAPER_OURS_BY_CF[1]: "ours CRC", derive.PAPER_OURS: "ours CF2",
            derive.PAPER_OURS_BY_CF[4]: "ours CF4", derive.PAPER_OURS_BY_CF[8]: "ours CF8"}
    d["label"] = d["variant"].map(keep).fillna(d["variant"])
    cols = {"l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "ld sectors",
            "sectors_per_request": "sectors/req",
            "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct": "ld eff %",
            "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy %",
            "lts__t_sector_hit_rate.pct": "L2 hit %", "dram_bytes": "DRAM bytes", "regs": "regs", "sm_imbalance": "SM imbalance"}
    out = d[["matrix", "N", "label", *[c for c in cols if c in d]]].rename(columns=cols).sort_values(["matrix", "N", "label"])
    f.files.append(fw.table(out, "T2_ncu_counters", caption="Nsight Compute counters per variant", fmt="{:.3g}"))
    er = out[(out["label"].isin(["authors Alg.1", "authors CRC"])) & (out["N"] == out["N"].max())]
    if len(er) >= 2:
        for m, s in er.groupby("matrix"):
            s = s.set_index("label")
            if {"authors Alg.1", "authors CRC"} <= set(s.index):
                f.text = (f"{m}, N = {int(s['N'].iloc[0])}: CRC cuts global-load sectors "
                          f"{s.loc['authors Alg.1', 'ld sectors'] / s.loc['authors CRC', 'ld sectors']:.2f}× and moves load efficiency "
                          f"{s.loc['authors Alg.1', 'ld eff %']:.0f}% → {s.loc['authors CRC', 'ld eff %']:.0f}% (paper, Pascal: 2.4×, 69% → 92%).")
                break
    f.text = f.text or f"{d['matrix'].nunique()} matrices profiled."
    return f


def f14_roofline(nc: pd.DataFrame, fw: FigureWriter, bw_gbs: float = 448.0, peak_gflops: float = 24000.0) -> Finding:
    f = Finding("F14", "Roofline: where each kernel sits (Nsight Compute, base clocks)")
    d = nc[(nc.get("mode") == "counters")].copy() if not nc.empty else nc
    if d.empty:
        f.skipped = "no ncu CSVs yet (X6)"
        return f
    nnz = d["nnz"] if "nnz" in d else None
    if nnz is None:
        f.skipped = "ncu rows lack nnz (join with features)"
        return f
    d["flops"] = 2 * d["nnz"] * d["N"]
    d["ai"] = d["flops"] / d["dram_bytes"]
    d["gflops"] = d["flops"] / (d["time_ms"] * 1e6)
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    x = np.logspace(-1, 2, 100)
    ax.plot(x, np.minimum(bw_gbs * x, peak_gflops), color=INK2, lw=1, ls="--", label="DRAM roof (448 GB/s)")
    for grp, color, lab in ((d["variant"].str.startswith("legacy"), PAPER, "authors"),
                            (d["variant"].map(derive.is_ours), OURS, "ours"),
                            (d["variant"].str.startswith("cusparse"), CUSPARSE, "cuSPARSE")):
        s = d[grp]
        ax.scatter(s["ai"], s["gflops"], s=14, color=color, edgecolor="white", linewidth=0.4, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("flops per DRAM byte")
    ax.set_ylabel("GFLOPS")
    ax.set_xlim(0.1, 100)
    ax.set_ylim(20, 3e4)
    ax.legend(fontsize=7, loc="upper left")
    f.files.append(fw.save(fig, "F14_roofline", d[["matrix", "N", "variant", "ai", "gflops", "dram_bytes", "time_ms"]]))
    above = (d["gflops"] > bw_gbs * d["ai"] * 1.02).sum()
    bw = d["dram_bytes"] / (d["time_ms"] * 1e6)
    f.text = (f"{len(d)} profiled calls; median arithmetic intensity {d['ai'].median():.2f} flop per DRAM byte "
              f"(0.5 if every B read hit DRAM). Median DRAM bandwidth {bw.median():.0f} GB/s, max {bw.max():.0f} of 448."
              + (f" ⚠ {above} points above the DRAM roof: check units." if above else ""))
    return f


def f15_stalls(nc: pd.DataFrame, fw: FigureWriter) -> Finding:
    from .ncu import STALL_COLS, STALLS
    f = Finding("F15", "Why warps wait: stall reasons per variant")
    d = nc[nc.get("mode") == "counters"] if not nc.empty else nc
    if d.empty:
        f.skipped = "no ncu CSVs yet (X6)"
        return f
    n = d["N"].max()
    m = d[d["N"] == n]["matrix"].iloc[0]
    s = d[(d["N"] == n) & (d["matrix"] == m)].set_index("variant")
    s = s[[c for c in STALL_COLS if c in s]].fillna(0)
    s.columns = [c.replace("smsp__average_warps_issue_stalled_", "").replace("_per_issue_active.ratio", "") for c in s.columns]
    top = s.sum().sort_values(ascending=False).index[:4].tolist()
    s["other"] = s.drop(columns=top).sum(axis=1)
    s = s[top + ["other"]]
    fig, ax = plt.subplots(figsize=(4.2, 0.26 * len(s) + 1.2))
    left = np.zeros(len(s))
    shades = [OURS, PAPER, CUSPARSE, CPU, "#c9c8c2"]
    for c, color in zip(s.columns, shades):
        ax.barh(range(len(s)), s[c], left=left, color=color, label=c.replace("_", " "), edgecolor="white", linewidth=1)
        left += s[c].values
    ax.set_yticks(range(len(s)), [short(v, 22) for v in s.index])
    ax.set_xlabel("cycles stalled per issued instruction")
    ax.set_title(f"{m}, N = {int(n)}")
    ax.legend(fontsize=7, loc="lower right")
    ax.invert_yaxis()
    f.files.append(fw.save(fig, "F15_stalls", s.reset_index()))
    f.text = f"Dominant stall on {m} at N = {int(n)}: {top[0].replace('_', ' ')} (memory-latency bound, as expected for SpMM)."
    return f


def f3_best_cf(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F3", "Which coarsening factor wins (the paper fixed CF = 2; its Fig. 9)")
    d = gt.dropna(subset=["tuned_cf"])
    if d.empty:
        f.skipped = "no tuned rows"
        return f
    tab = d.pivot_table(index="N", columns="tuned_cf", values="matrix", aggfunc="count").fillna(0)
    tab = tab.reindex(columns=[c for c in (1, 2, 4, 8) if c in tab.columns])
    fig, ax = plt.subplots(figsize=(3.4, 0.32 * len(tab) + 1.2))
    share = tab.div(tab.sum(axis=1), axis=0)
    ax.imshow(share.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            ax.text(j, i, f"{int(tab.values[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if share.values[i, j] > 0.55 else "black")
    ax.set_xticks(range(tab.shape[1]), [f"CF {int(c)}" for c in tab.columns])
    ax.set_yticks(range(tab.shape[0]), [f"N = {int(n)}" for n in tab.index])
    ax.grid(False)
    ax.set_title("matrices whose best config uses each CF")
    f.files.append(fw.save(fig, "F3_best_cf_counts", tab.reset_index()))
    total = tab.sum()
    f.text = "Best CF across all (matrix, N): " + ", ".join(f"CF {int(c)} ×{int(v)}" for c, v in total.items()) + "."
    return f


def f13_selector(df: pd.DataFrame, feats, fw: FigureWriter, raw_root: str = "") -> Finding:
    from . import selector as S
    f = Finding("F13", "Learned configuration selector: how close to the best configuration?")
    ds = S.build(df, feats)
    if ds.samples["matrix"].nunique() < 6:
        f.skipped = "needs autotune (X2) data on at least 6 matrices"
        return f
    ev = S.evaluate(ds, df)
    h = ev["held"]
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    for k, color, lab in (("selector", OURS, "learned selector"), ("paper", PAPER, "paper default"),
                          ("fixed", EXTRA, f"best fixed {ev['fixed']}"), ("cusparse_best", CUSPARSE, "best cuSPARSE")):
        v = np.sort(h[f"q_{k}"].dropna().values)
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, lw=1.6,
                    label=f"{lab} ({stats.geomean(v):.2f})")
    ax.axvline(ev["ceiling_test"], color=INK2, ls="--", lw=1)
    ax.text(ev["ceiling_test"], 0.02, " portfolio ceiling", fontsize=7, color=INK2, rotation=90, va="bottom")
    ax.set_xlabel("t_best ÷ t_chosen (1 = optimal)")
    ax.set_ylabel("share of held-out (matrix, N)")
    ax.legend(fontsize=7, loc="upper left")
    f.files.append(fw.save(fig, "F13_selector", h))
    fw.table(ev["lomo"], "T4_selector_lomo")
    with open(os.path.join(fw.tables, "selector_tree.txt"), "w") as fh:
        fh.write(ev["tree_text"])
    online = ""
    sel = df[df["valid"] & (df["variant"] == "selector")]
    if len(sel):
        import glob
        import json
        seen = None  # the tree used for these rows, as stamped by bench_gpu into <csv>.meta.jsonl
        for src in sel["source"].unique():
            meta = os.path.join(raw_root, src + ".meta.jsonl")
            if os.path.exists(meta):
                for line in open(meta):
                    tr = json.loads(line).get("selector_trained_on")
                    if tr is not None:
                        seen = (seen or set()) | set(filter(None, tr.split(",")))
        q = [ds.oracle.get((m, int(n)), np.nan) / t for m, n, t in zip(sel["matrix"], sel["N"], sel["time_ms_med"])]
        kind = ("unknown provenance" if seen is None else
                "in-sample: the deployed tree was trained on these matrices" if set(sel["matrix"]) & seen else
                "held-out: the deployed tree never saw these matrices")
        online = (f" Measured in the kernel launcher (X10, {len(sel)} runs): {stats.geomean([x for x in q if np.isfinite(x)]):.3f} "
                  f"of the X2 oracle ({kind}" + ("; re-run X10 with train_selector.py --model train for a held-out number)." if "in-sample" in kind else ")."))
    f.text = (f"Held-out ({len(ev['test'])} matrices, {len(h)} samples), geomean t_best ÷ t_chosen: selector {stats.geomean(h['q_selector']):.3f}, "
              f"paper default {stats.geomean(h['q_paper']):.3f}, best fixed {stats.geomean(h['q_fixed']):.3f}, perfect choice within the "
              f"{len(ev['portfolio'])}-config portfolio {ev['ceiling_test']:.3f}. Leave-one-matrix-out: {stats.geomean(ev['lomo']['q_selector']):.3f}. "
              f"Depth {ev['depth']} chosen by CV on training matrices.{online}")
    return f


def t5_gcn(tg: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T5", "End to end: 2-layer GCN training epoch and aggregation time (PyTorch op)")
    if tg.empty:
        f.skipped = "no torch_gcn results (X11)"
        return f
    p = tg.pivot_table(index=["graph", "hidden"], columns="backend", values=["epoch_ms_med", "agg_ms_med"])
    out = pd.DataFrame(index=p.index)
    for b in ("torch_sparse", "ours_selector", "ours_paper"):
        if ("epoch_ms_med", b) in p:
            out[f"epoch_ms_{b}"] = p[("epoch_ms_med", b)]
            out[f"agg_ms_{b}"] = p[("agg_ms_med", b)]
    out["epoch_speedup_vs_torch"] = out["epoch_ms_torch_sparse"] / out["epoch_ms_ours_selector"]
    out["agg_speedup_vs_torch"] = out["agg_ms_torch_sparse"] / out["agg_ms_ours_selector"]
    out["selector_vs_paper_agg"] = out["agg_ms_ours_paper"] / out["agg_ms_ours_selector"]
    out = out.reset_index()
    f.files.append(fw.table(out, "T5_gcn", caption="GCN epoch and aggregation times", fmt="{:.3g}"))
    best = out.loc[out["epoch_speedup_vs_torch"].idxmax()]
    f.text = (f"Training epoch vs torch.sparse (cuSPARSE, incl. its backward): geomean {stats.geomean(out['epoch_speedup_vs_torch']):.2f}× faster "
              f"(max {best['epoch_speedup_vs_torch']:.2f}× on {best['graph']}, hidden {int(best['hidden'])}); aggregation alone "
              f"{stats.geomean(out['agg_speedup_vs_torch']):.2f}×; selector vs paper config on aggregation {stats.geomean(out['selector_vs_paper_agg']):.2f}× "
              f"(max {out['selector_vs_paper_agg'].max():.2f}×). Features and labels are random with the real datasets' dimensions.")
    return f
