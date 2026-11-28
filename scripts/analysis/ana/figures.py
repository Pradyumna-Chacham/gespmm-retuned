"""Every figure and table of the analysis. Each function returns a Finding with a one-line,
data-derived statement, or a skip reason when its inputs are missing."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import derive, load, stats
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


def _wtl(d: pd.DataFrame) -> tuple[int, int, int, int]:
    """Win / tie / loss of tuned vs best cuSPARSE with the noise-aware tie band, and the number of pairs
    with both times finite (matrices missing either time, e.g. cit-Patents, are not counted)."""
    w = t = l = 0
    for _, x in d.iterrows():
        s = x.get("sp_tuned_vs_cusparse", np.nan)
        if not np.isfinite(s):
            continue
        band = stats.tie_threshold(x.get("cv_tuned", np.nan), x.get("cv_cusparse", np.nan))
        w, t, l = (w + 1, t, l) if s > 1 + band else (w, t, l + 1) if s < 1 - band else (w, t + 1, l)
    return w, t, l, w + t + l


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
    has_row = "t_tuned_row" in gt and gt["t_tuned_row"].notna().any()
    for ax, n in zip(axes, Ns):
        d = gt[gt["N"] == n].set_index("matrix").reindex(order)
        h = 0.22 if has_row else 0.26
        ax.barh(y - h, d.get("gflops_legacy2"), h, color=PAPER, label="authors' kernel, CF 2")
        ax.barh(y, d.get("gflops_tuned"), h, color=OURS, label="ours, tuned")
        ax.barh(y + h, d.get("gflops_cusparse_best"), h, color=CUSPARSE, label="best cuSPARSE")
        if has_row:
            ax.barh(y + 2 * h, 2.0 * d["nnz"] * d["N"] / (d["t_tuned_row"] * 1e6), h, color=EXTRA, label="tuned, row split only")
        ax.set_title(f"N = {n}")
        ax.set_xlabel("GFLOPS")
        ax.set_yticks(y, [short(m, 18) for m in order])
        ax.invert_yaxis()
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5 * len(Ns), 1.06), ncol=4 if has_row else 3)
    data = gt[gt["N"].isin(Ns)][["matrix", "N", "gflops_legacy2", "gflops_tuned", "gflops_cusparse_best"]].copy()
    if has_row:
        data["gflops_tuned_row"] = 2.0 * gt.loc[data.index, "nnz"] * data["N"] / (gt.loc[data.index, "t_tuned_row"] * 1e6)
    f.files.append(fw.save(fig, "F1_gflops_per_matrix", data))
    d = gt[gt["N"] == Ns[-1]]
    pairs = int(np.isfinite(d["sp_tuned_vs_cusparse"]).sum())
    wins = int((d["sp_tuned_vs_cusparse"] > 1).sum())
    w, t, l, _ = _wtl(d)
    f.text = (f"At N = {Ns[-1]}, the tuned kernel beats the best cuSPARSE algorithm on {wins} of {pairs} matrices with both timings "
              f"(strict, ratio > 1); with T1's noise band: {w}/{t}/{l} (W/T/L). Bars sorted by mean degree, top = sparsest.")
    return f


def t1_speedups(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("T1", "Geometric-mean speedups by N (Table VII analogue)")
    if gt.empty:
        f.skipped = "no GPU data"
        return f
    rows = []
    for n, d in gt.groupby("N"):
        r = {"N": int(n), "matrices": int(d["matrix"].nunique()),
             "pairs": int(np.isfinite(d["sp_tuned_vs_cusparse"]).sum()) if "sp_tuned_vs_cusparse" in d else 0}
        for key, col in (("tuned_vs_cusparse_best", "sp_tuned_vs_cusparse"),
                         ("authors_cf2_vs_cusparse_best", "sp_legacy2_vs_cusparse"),
                         ("tuned_vs_authors_cf2", "sp_tuned_vs_legacy2"),
                         ("tuned_vs_ours_paper_cfg", "sp_tuned_vs_paper"),
                         ("ours_vs_authors_same_cfg", "sp_ours_vs_legacy_same_cfg"),
                         ("tuned_row_vs_cusparse_best", "sp_row_vs_cusparse")):
            g, lo, hi = stats.geomean_ci(d[col]) if col in d else (np.nan,) * 3
            r[key], r[key + "_lo"], r[key + "_hi"] = g, lo, hi
        # win / tie / loss of tuned vs best cuSPARSE, with a noise-aware tie band
        w, t, l, _ = _wtl(d)
        r["win_tie_loss"] = f"{w}/{t}/{l}"
        r["wilcoxon_p"] = stats.wilcoxon_p(d.get("t_tuned"), d.get("t_cusparse_best"))
        rows.append(r)
    t = pd.DataFrame(rows)
    show = t[["N", "matrices", "pairs"]].copy()
    for key, label in (("tuned_vs_cusparse_best", "tuned / cuSPARSE-best"), ("authors_cf2_vs_cusparse_best", "authors CF2 / cuSPARSE-best"),
                       ("tuned_vs_authors_cf2", "tuned / authors CF2"), ("ours_vs_authors_same_cfg", "ours / authors, same cfg"),
                       ("tuned_row_vs_cusparse_best", "tuned (row split only) / cuSPARSE-best")):
        show[label] = [_fmt_ci(a, b, c) for a, b, c in zip(t[key], t[key + "_lo"], t[key + "_hi"])]
    show["W/T/L vs cuSPARSE"] = t["win_tie_loss"]
    show["Wilcoxon p"] = t["wilcoxon_p"].map(lambda p: f"{p:.3g}" if np.isfinite(p) else "–")
    fw.table(t, "T1_speedups_raw")
    f.files.append(fw.table(show, "T1_speedups", caption="Geomean speedups with 95% bootstrap CIs over matrices"))
    last = t.iloc[-1]
    fw.macro("headlineN", str(int(last["N"])))
    for key, m in (("tuned_vs_cusparse_best", "tunedVsCusparse"), ("authors_cf2_vs_cusparse_best", "authorsVsCusparse"),
                   ("tuned_vs_authors_cf2", "tunedVsAuthors"), ("ours_vs_authors_same_cfg", "oursVsAuthorsSameCfg"),
                   ("tuned_vs_ours_paper_cfg", "tunedVsPaperCfg")):
        fw.macro(m, last[key])
        fw.macro(m + "CI", f"[{last[key + '_lo']:.2f}, {last[key + '_hi']:.2f}]")
    fw.macro("tunedRowVsCusparse", last["tuned_row_vs_cusparse_best"])
    fw.macro("winTieLoss", last["win_tie_loss"])
    fw.macro("matricesHeadline", str(int(last["matrices"])))
    fw.macro("pairsHeadline", str(int(last["pairs"])))
    f.text = (f"At N = {int(last['N'])}: tuned vs best cuSPARSE {_fmt_ci(last['tuned_vs_cusparse_best'], last['tuned_vs_cusparse_best_lo'], last['tuned_vs_cusparse_best_hi'])} over {int(last['pairs'])} matrices with both timings ({int(last['matrices'])} listed); "
              f"the authors' CF 2 kernel vs best cuSPARSE {_fmt_ci(last['authors_cf2_vs_cusparse_best'], last['authors_cf2_vs_cusparse_best_lo'], last['authors_cf2_vs_cusparse_best_hi'])} "
              f"(paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L {last['win_tie_loss']}."
              + (f" Tuned includes merge path and binning; row split alone: {_fmt_ci(last['tuned_row_vs_cusparse_best'], last['tuned_row_vs_cusparse_best_lo'], last['tuned_row_vs_cusparse_best_hi'])}."
                 if np.isfinite(last["tuned_row_vs_cusparse_best"]) else ""))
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
    texts, rhos = [], {}
    for n in Ns:
        s = d[d["N"] == n]
        axes[0].scatter(s["mean_deg"], s["sp_crc_vs_naive"], s=18, marker=marks.get(n, "o"), color=OURS,
                        alpha=0.35 + 0.2 * Ns.index(n), label=f"N = {n}", edgecolor="white", linewidth=0.5)
        axes[1].scatter(s["tile_fill"], s["sp_crc_vs_naive"], s=18, marker=marks.get(n, "o"), color=OURS,
                        alpha=0.35 + 0.2 * Ns.index(n), edgecolor="white", linewidth=0.5)
        rho, p, k = stats.spearman(s["tile_fill"], s["sp_crc_vs_naive"])
        texts.append(f"N={n}: ρ={rho:.2f} (p={p:.2g}, n={k})")
        rhos[n] = rho
    for ax in axes:
        ax.axhline(1, color=INK2, lw=1, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("mean nonzeros per row")
    axes[1].set_xlabel("CRC tile fill (nnz ÷ 32·tiles)")
    axes[0].set_ylabel("CRC ÷ naive speedup")
    axes[0].legend()
    f.files.append(fw.save(fig, "F5_H1_crc_vs_degree", d[["matrix", "N", "mean_deg", "tile_fill", "sp_crc_vs_naive"]]))
    ok = [n for n, r in rhos.items() if r >= 0.8]
    verdict = (f"H1 supported at N = {', '.join(map(str, ok))} (ρ ≥ 0.8)" if ok else "H1 not supported: ρ < 0.8 at every N")
    f.text = "Spearman rank correlation of CRC's speedup with tile fill: " + "; ".join(texts) + f". H1 predicts ρ > 0.8. {verdict}."
    return f


def f6_h2(gt: pd.DataFrame, fw: FigureWriter, feats=None) -> Finding:
    f = Finding("F6", "H2: best coarsening factor over the density × skew grid")
    d = gt[gt["matrix"].str.startswith("grid_")].copy()
    if d.empty or "tuned_cf" not in d:
        f.skipped = "no grid matrices tuned"
        return f
    d["d"] = d["matrix"].str.extract(r"grid_d(\d+)_")[0].astype(int)
    d["c"] = d["matrix"].str.extract(r"_cov([\d.]+)$")[0].astype(float)
    d["gain_vs_cf1"] = d["t_best_cf1"] / d["t_tuned_nosw"] if "t_best_cf1" in d and "t_tuned_nosw" in d else np.nan
    n_cells = int(feats.index.str.startswith("grid_").sum()) if feats is not None else d["matrix"].nunique()
    Ns = sorted(d["N"].unique())
    cols = 3 if len(Ns) > 2 else len(Ns)
    rows_ = int(np.ceil(len(Ns) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.0 * cols, 2.7 * rows_), sharex=True, sharey=True, squeeze=False)
    for ax, n in zip(axes.ravel(), Ns):
        piv = d[d["N"] == n].pivot_table(index="d", columns="c", values="tuned_cf")
        ax.imshow(np.log2(piv.values.astype(float)), cmap=SEQ, vmin=-0.5, vmax=3.5, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=8, color="white" if v >= 4 else "black")
        ax.set_title(f"best CF, N = {int(n)}")
        ax.grid(False)
    for ax in axes.ravel()[len(Ns):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("CoV of row lengths (skew)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean degree")
    f.files.append(fw.save(fig, "F6_H2_best_cf_heatmap", d[["matrix", "N", "d", "c", "tuned_cf", "gain_vs_cf1"]]))
    parts, sup, all1, mixed = [], [], [], []
    for n in Ns:
        s = d[d["N"] == n]
        cnt = ", ".join(f"CF {int(k)}: {v}" for k, v in s["tuned_cf"].value_counts().sort_index().items())
        rho, p, k = stats.spearman(s["c"], s["tuned_cf"])
        rtxt = f"ρ = {rho:.2f} (p = {p:.2g})" if np.isfinite(rho) else "ρ undefined (constant)"
        parts.append(f"N = {int(n)}: {cnt}; {rtxt}")
        if np.isfinite(rho) and rho < 0 and p < 0.05:
            sup.append(int(n))
        elif s["tuned_cf"].nunique() == 1 and s["tuned_cf"].iloc[0] == 1:
            all1.append(int(n))
        else:
            mixed.append(int(n))
    if sup:
        verdict = f"H2 supported at N = {', '.join(map(str, sup))} (ρ < 0, p < 0.05)"
        rest = [("best CF is 1 in all cells", all1), ("mixed", mixed)]
        rest = [f"{lab} at N = {', '.join(map(str, v))}" for lab, v in rest if v]
        if rest:
            verdict += "; not elsewhere (" + "; ".join(rest) + ")"
    else:
        rest = [(lab, v) for lab, v in (("best CF is 1 in all cells", all1), ("mixed", mixed)) if v]
        verdict = "H2 not supported (" + "; ".join(f"{lab} at N = {', '.join(map(str, v))}" for lab, v in rest) + ")"
    f.text = (f"{d['matrix'].nunique()} of {n_cells} grid cells measured. Cells by best CF, and Spearman ρ(CoV, best CF) pooled over cells: "
              + "; ".join(parts) + f". H2 predicts ρ < 0. {verdict}.")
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
    fw.macro("gpuVsCpuSmallN", gm.iloc[0], "{:.1f}")
    fw.macro("gpuVsCpuLargeN", gm.iloc[-1], "{:.1f}")
    f.text = (f"Geomean GPU speedup over the best CPU variant: " + ", ".join(f"N={int(n)}: {v:.1f}×" for n, v in gm.items())
              + f". Spearman ρ(N, speedup) = {rho:.2f}; H4 predicts the ratio grows with N.")
    return f


# ------------------------------------------------------------------ tuning, ablations, scaling
def f30_decomp(gt: pd.DataFrame, feats, fw: FigureWriter) -> Finding:
    """H6 / H8: what merge path and row binning buy over the best row-split configuration, against skew."""
    f = Finding("F30", "H6 / H8: merge path and row binning vs the best row split, by skew")
    need = ("sp_merge_vs_row", "sp_bin_vs_row", "cov")
    if gt.empty or any(c not in gt for c in need) or gt["sp_merge_vs_row"].notna().sum() == 0:
        f.skipped = "needs merge-path and row-split sweeps (nov2026 X2)"
        return f
    d = gt.dropna(subset=["sp_merge_vs_row"]).copy()
    Ns = sorted(d["N"].unique())[:6]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), Ns):
        s = d[d["N"] == n]
        x = s["cov"].clip(lower=0.01)
        ax.scatter(x, s["sp_merge_vs_row"], s=14, color=OURS, alpha=0.7, edgecolor="white", linewidth=0.4, label="merge path")
        ax.scatter(x, s["sp_bin_vs_row"], s=14, color=EXTRA, alpha=0.7, edgecolor="white", linewidth=0.4, marker="s", label="row binning")
        ax.axhline(1, color=INK2, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4])
        ax.set_yticks([], minor=True)
        ax.set_yticklabels(["0.5", "1", "2", "4"])
        ax.set_title(f"N = {int(n)}")
    for ax in axes.ravel()[len(Ns):]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("CoV of row lengths")
    for ax in axes[:, 0]:
        ax.set_ylabel("best row split ÷ variant")
    axes[0, 0].legend(loc="upper left")
    out = d[d["N"].isin(Ns)][["matrix", "N", "cov", "sp_merge_vs_row", "sp_bin_vs_row"]].copy()
    out["cov_plotted"] = out["cov"].clip(lower=0.01)
    f.files.append(fw.save(fig, "F30_decomp", out))
    parts, hi_g, lo_g = [], {}, {}
    for n in Ns:
        s = d[d["N"] == n]
        hi, lo = s[s["cov"] >= 2]["sp_merge_vs_row"], s[s["cov"] < 1]["sp_merge_vs_row"]
        hi_g[n] = stats.geomean(hi) if len(hi) else np.nan
        lo_g[n] = stats.geomean(lo) if len(lo) else np.nan
        parts.append(f"N = {int(n)}: {hi_g[n]:.3f}× over {len(hi)} matrices with CoV ≥ 2 ({int((hi > 1.005).sum())} wins), "
                     f"{lo_g[n]:.3f}× over {len(lo)} with CoV < 1 ({int((lo > 1.005).sum())} wins)")
    fails = [f"N = {int(n)} (CoV ≥ 2 geomean {hi_g[n]:.3f}×)" for n in Ns if not hi_g[n] > 1]
    fails += [f"N = {int(n)} (CoV < 1 geomean {lo_g[n]:.3f}×)" for n in Ns if lo_g[n] > 1.02]
    h6 = "H6 holds" if not fails else "H6 fails at " + ", ".join(fails)
    fw.macro("h6MergeSkewGeomean", hi_g[Ns[-1]], "{:.2f}")
    c = d[(d["cov"] >= 2) & (d["N"] <= 32) & (d["sp_merge_vs_row"] > 1.005)]
    share = ((c["sp_bin_vs_row"] - 1) / (c["sp_merge_vs_row"] - 1)).dropna()
    if len(share):
        med = float(share.median())
        fw.macro("h8BinShare", med, "{:.2f}")
        h8 = f"H8 {'holds' if med >= 0.5 else 'fails'}: binning gets a median {med:.2f} of merge's gain ({len(share)} cells, CoV ≥ 2, N ≤ 32; holds if ≥ 0.5)"
    else:
        h8 = "H8 not testable (no CoV ≥ 2, N ≤ 32 cell where merge wins with a binning time)"
    f.text = ("Geomean of best row split ÷ best merge path, per N: " + "; ".join(parts) + f". {h6} (needs > 1 at CoV ≥ 2 for every N and ≤ 1.02 at CoV < 1). {h8}.")
    return f


def f31_crossover(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    """H7: over the density × skew grid, from which CoV on merge path or binning beats the row split."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    f = Finding("F31", "H7: crossover CoV from row split to merge path / binning")
    if gt.empty or "tuned_decomp" not in gt or "t_tuned_row" not in gt or not (gt["t_tuned_merge"].notna().any() or gt["t_tuned_bin"].notna().any()):
        f.skipped = "needs merge-path or row-binning sweeps (nov2026 X2)"
        return f
    d = gt[gt["matrix"].str.startswith("grid_") & gt["tuned_decomp"].notna()].copy()
    if d.empty:
        f.skipped = "no grid matrices tuned"
        return f
    d["d"] = d["matrix"].str.extract(r"grid_d(\d+)_")[0].astype(int)
    d["c"] = d["matrix"].str.extract(r"_cov([\d.]+)$")[0].astype(float)
    d["ratio"] = d["t_tuned_row"] / d["t_tuned"]
    code = {"row": 0, "bin": 1, "merge": 2}
    cmap = ListedColormap(["#e4e3df", EXTRA, OURS])
    Ns = sorted(d["N"].unique())[:6]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.6), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), Ns):
        s = d[d["N"] == n]
        win = s.pivot_table(index="d", columns="c", values="tuned_decomp", aggfunc="first")
        rat = s.pivot_table(index="d", columns="c", values="ratio")
        ax.imshow(win.apply(lambda col: col.map(code)).values.astype(float), cmap=cmap, vmin=-0.5, vmax=2.5, aspect="auto")
        ax.set_xticks(range(win.shape[1]), [f"{c:g}" for c in win.columns])
        ax.set_yticks(range(win.shape[0]), win.index)
        for i in range(win.shape[0]):
            for j in range(win.shape[1]):
                v = rat.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if win.values[i, j] == "merge" else "black")
        ax.set_title(f"N = {int(n)}")
        ax.grid(False)
    for ax in axes.ravel()[len(Ns):]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("CoV of row lengths (skew)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean degree")
    fig.legend(handles=[Patch(color="#e4e3df", label="row split"), Patch(color=EXTRA, label="row binning"), Patch(color=OURS, label="merge path")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    rows, cross = [], {}
    for (n, dd), g in d.sort_values("c").groupby(["N", "d"]):
        wins = (g["tuned_decomp"] != "row").values
        cs = g["c"].values
        cx = np.nan
        for i in range(len(cs)):
            if wins[i:].all():
                cx = cs[i]
                break
        cross[(int(n), int(dd))] = cx
    for r in d.itertuples():
        rows.append({"N": int(r.N), "d": r.d, "c": r.c, "winner": r.tuned_decomp, "ratio": r.ratio})
    f.files.append(fw.save(fig, "F31_crossover", pd.DataFrame(rows).sort_values(["N", "d", "c"])))
    parts = []
    for n in Ns:
        v = [x for (nn, _), x in cross.items() if nn == int(n)]
        fin = [x for x in v if np.isfinite(x)]
        parts.append(f"N = {int(n)}: " + (f"{min(fin):g}–{max(fin):g} ({len(fin)} of {len(v)} densities)" if fin else f"none ({len(v)} densities)"))
    allc = [x for x in cross.values() if np.isfinite(x)]
    if allc:
        fw.macro("h7CrossoverMedian", float(np.median(allc)), "{:.2f}")
    f.text = ("Crossover CoV (smallest skew from which merge path or binning wins at every larger skew), range over densities: " + "; ".join(parts)
              + (f". Median over all (N, d) with one: {np.median(allc):g} ({len(allc)} of {len(cross)})." if allc else ". No (N, d) has a crossover.")
              + " Cells show best row split ÷ tuned.")
    return f


def f33_h3_matched(gt: pd.DataFrame, ct: pd.DataFrame, fw: FigureWriter) -> Finding:
    """H3 matched: GPU vs CPU throughput over the same density x skew grid, each series normalized to its own CoV 0 cell."""
    f = Finding("F33", "H3 matched: skew penalty on the GPU vs the CPU, same grid matrices")
    need = ("t_tuned_row", "t_tuned")
    if gt.empty or any(c not in gt for c in need) or ct is None or ct.empty or "t_dynamic" not in ct:
        f.skipped = "needs grid matrices with GPU row-split / tuned and CPU static / dynamic rows"
        return f
    d = gt[gt["matrix"].str.startswith("grid_")].merge(ct[["matrix", "N", "t_static", "t_dynamic"]], on=["matrix", "N"], how="inner")
    if d.empty or not d["t_dynamic"].notna().any():
        f.skipped = "no grid matrices with CPU rows"
        return f
    d["d"] = d["matrix"].str.extract(r"grid_d(\d+)_")[0].astype(int)
    d["c"] = d["matrix"].str.extract(r"_cov([\d.]+)$")[0].astype(float)
    series = (("t_tuned_row", "GPU row split", EXTRA, "-"), ("t_tuned", "GPU tuned (merge path / binning)", OURS, "-"),
              ("t_static", "CPU static", CPU, ":"), ("t_dynamic", "CPU dynamic", CPU, "-"))
    rec = []
    for col, lab, _, _ in series:
        d["tp_" + col] = 2.0 * d["nnz"] * d["N"] / d[col]
    for (n, dd), g in d.groupby(["N", "d"]):
        base = g[g["c"] == 0]
        if base.empty:
            continue
        for _, r in g.iterrows():
            for col, lab, _, _ in series:
                b = base["tp_" + col].iloc[0]
                if np.isfinite(r["tp_" + col]) and np.isfinite(b) and b > 0:
                    rec.append({"N": int(n), "d": int(dd), "c": r["c"], "series": lab, "norm": r["tp_" + col] / b})
    if not rec:
        f.skipped = "no grid CoV 0 baseline cells"
        return f
    t = pd.DataFrame(rec)
    Ns = sorted(t["N"].unique())
    cols = 3 if len(Ns) > 2 else len(Ns)
    nr = int(np.ceil(len(Ns) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(3.3 * cols, 2.8 * nr + 0.4), sharex=True, sharey=True, squeeze=False)
    xmap = lambda c: np.where(np.asarray(c, float) == 0, 0.25, c)  # noqa: E731  CoV 0 on a log axis
    gm = t.groupby(["N", "series", "c"])["norm"].apply(stats.geomean).rename("gm").reset_index()
    for ax, n in zip(axes.ravel(), Ns):
        for col, lab, color, ls in series:
            for dd, g in t[(t["N"] == n) & (t["series"] == lab)].groupby("d"):
                g = g.sort_values("c")
                ax.plot(xmap(g["c"]), g["norm"], color=color, ls=ls, lw=0.6, alpha=0.3)
            g = gm[(gm["N"] == n) & (gm["series"] == lab)].sort_values("c")
            ax.plot(xmap(g["c"]), g["gm"], color=color, ls=ls, lw=2.2, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        cs = sorted(t["c"].unique())
        ax.set_xticks(xmap(cs), ["0" if c == 0 else f"{c:g}" for c in cs])
        ax.minorticks_off()
        ax.axhline(1, color=INK2, lw=0.8, ls="--")
        ax.set_title(f"N = {int(n)}")
    for ax in axes.ravel()[len(Ns):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("CoV of row lengths (0 shown at left)")
    for ax in axes[:, 0]:
        ax.set_ylabel("throughput ÷ own CoV 0 cell")
    h, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    out = t.copy()
    out["c_plotted"] = xmap(out["c"])
    f.files.append(fw.save(fig, "F33_h3_matched", out.sort_values(["N", "series", "d", "c"])))
    fw.table(gm.rename(columns={"gm": "geomean_over_d_normalized_throughput"}), "F33_h3_matched_geomeans")
    parts, holds, recov = [], [], {}
    for n in Ns:
        gg = gm[gm["N"] == n]
        v = lambda lab, c: float(gg[(gg["series"] == lab) & (gg["c"] == c)]["gm"].iloc[0]) if len(gg[(gg["series"] == lab) & (gg["c"] == c)]) else np.nan  # noqa: E731
        nf = lambda x: f"{x:.2f}" if np.isfinite(x) else "–"  # noqa: E731
        cells = "; ".join(f"{lab} {nf(v(lab, 4))} / {nf(v(lab, 16))}" for _, lab, _, _ in series)
        parts.append(f"N = {int(n)} ({cells})")
        row16, dyn16, tun16 = v("GPU row split", 16), v("CPU dynamic", 16), v("GPU tuned (merge path / binning)", 16)
        if np.isfinite(row16) and np.isfinite(dyn16) and row16 / dyn16 < 0.9:
            holds.append(int(n))
            recov[int(n)] = np.log(tun16 / row16) / np.log(dyn16 / row16)
    last = Ns[-1]
    gl = gm[(gm["N"] == last) & (gm["c"] == 16)].set_index("series")["gm"]
    if "GPU row split" in gl and "CPU dynamic" in gl:
        fw.macro("h3MatchedRowVsCpu16", gl["GPU row split"] / gl["CPU dynamic"], "{:.2f}")
    if not any(np.isfinite(gm[(gm["c"] == 16)]["gm"])):
        verdict = "H3 matched verdict not testable (no CoV 16 cells)"
    elif holds:
        verdict = (f"H3 (the skew penalty is GPU-specific) holds at N = {', '.join(map(str, holds))} where GPU row split loses more than CPU dynamic at CoV 16 "
                   f"(ratio of normalized throughputs < 0.9), and merge path recovers " + ", ".join(f"{recov[n] * 100:.0f}% of the gap at N = {n}" for n in holds) + " (log scale)")
    else:
        verdict = "H3 (the skew penalty is GPU-specific) does not hold at any N: GPU row split does not lose more than CPU dynamic at CoV 16 (ratio < 0.9)"
    f.text = ("Throughput normalized to each series' own CoV 0 cell, geomean over densities, at CoV 4 / CoV 16: " + "; ".join(parts) + f". {verdict}.")
    return f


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
    fw.macro("tuningGain", g)
    fw.macro("tuningGainMax", d["sp_tuned_vs_paper"].max())
    f.text = f"Tuning gains {_fmt_ci(g, lo, hi)} over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max {d['sp_tuned_vs_paper'].max():.2f}×."
    return f


def f12_ablations(g: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F12", "Ablations at N = 512: vector width, read-only path, row swizzle, long-row split, 64-wide tile")
    n = 512
    d = gt[gt["N"] == n].copy()
    if d.empty:
        f.skipped = "no N = 512 data"
        return f
    d["vec_gain"] = d["t_best_vec1"] / d["t_tuned_nosw"]
    d["swizzle_gain"] = d["t_tuned_nosw"] / d["t_tuned_sw"]
    d["split_gain"] = d["t_tuned_nosw"] / d["t_tuned_sp"] if "t_tuned_sp" in d else np.nan
    d["tile64_gain"] = d["t_tuned_nosw"] / d["t_tuned_t64"] if "t_tuned_t64" in d else np.nan
    ldg = []
    gp = g[(g["N"] == n) & (g["kernel"] == "crc") & (g["swizzle"] != 1) & (g["split"] != 1) & (g["sub"] == 32) & (g["tile"] == 32)]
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
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 0.24 * len(d) + 1.3), sharey=True)
    order = d.sort_values("vec_gain")["matrix"].tolist()
    y = np.arange(len(order))
    for ax, col, color, title in zip(axes, ["vec_gain", "ldg_gain", "swizzle_gain", "split_gain", "tile64_gain"],
                                     [OURS, PAPER, EXTRA, CUSPARSE, INK2],
                                     ["best VEC > 1 ÷ VEC 1", "LDG on ÷ off", "swizzle ÷ no swizzle", "split ÷ no split", "tile 64 ÷ tile 32"]):
        v = d.set_index("matrix").reindex(order)[col]
        ax.scatter(v, y, color=color, s=16, zorder=3)
        ax.axvline(1, color=INK2, lw=1, ls="--")
        ax.set_title(title)
        ax.set_yticks(y, [short(m, 16) for m in order])
        ax.set_xlabel("speedup")
    f.files.append(fw.save(fig, "F12_ablations", d[["matrix", "vec_gain", "ldg_gain", "swizzle_gain", "split_gain", "tile64_gain"]]))
    gains = [(lbl, stats.geomean(d[c])) for lbl, c in (("vector loads", "vec_gain"), ("read-only path", "ldg_gain"), ("row swizzle", "swizzle_gain"))]
    f.text = ("Geomean at N = 512: " + ", ".join(f"{lbl} {v:.3f}×" for lbl, v in gains if np.isfinite(v))
              + (" (swizzle only re-runs each matrix's 3 fastest configs)." if d["swizzle_gain"].notna().any() else ".")
              + (f" Long-row split, on the {d['split_gain'].notna().sum()} matrices where it ran: geomean "
                 f"{stats.geomean(d['split_gain'].dropna()):.2f}×, best {d['split_gain'].max():.2f}× ({d.loc[d['split_gain'].idxmax(), 'matrix']})."
                 if d["split_gain"].notna().any() else ""))
    t64 = d["tile64_gain"].dropna()
    if len(t64):  # the autotuner keeps whichever is faster, so report the raw ratio: < 1 means the wide tile lost
        f.text += (f" 64-wide tile on {len(t64)} matrices: geomean {stats.geomean(t64):.2f}×, faster on {int((t64 > 1).sum())}"
                   f" (best {t64.max():.2f}×).")
        fw.macro("tileSixtyFourGain", stats.geomean(t64))
    if d["split_gain"].notna().any():
        fw.macro("splitGainGeomean", stats.geomean(d["split_gain"].dropna()))
        fw.macro("splitGainMax", d["split_gain"].max())
    return f


def t8_option_value(g: pd.DataFrame, fw: FigureWriter) -> Finding:
    """What each optional knob is worth to the autotuner: best time without it ÷ best time with it
    (D-152). F12's ratios compare a knob always on against always off; this is the honest measure of
    a knob the autotuner only keeps where it wins."""
    f = Finding("T8", "What each optional knob is worth to the autotuner (best without ÷ best with)")
    ours = g[g["variant"].map(derive.is_ours)]
    if ours.empty or "tile" not in ours:
        f.skipped = "no autotune rows (X2)"
        return f
    knobs = {"row swizzle": ours["swizzle"] == 1, "long-row split": ours["split"] == 1,
             "64-wide tile": ours["tile"] == 64, "sub-warp rows": ours["sub"] != 32,
             "merge path": ours["merge"] > 0, "row binning": ours["bins"] == 1}
    rows = []
    for n in sorted(ours["N"].unique()):
        o = ours[ours["N"] == n]
        t_all = o.groupby("matrix")["t"].min()
        r0 = {"N": int(n), "matrices": len(t_all)}
        for name, mask in knobs.items():
            # sub-warp is in the autotune grid only for N <= 32; above that only X4's re-runs of other N's winners have it
            if not mask.loc[o.index].any() or (name == "sub-warp rows" and n > 32):
                continue
            r = (o[~mask.loc[o.index]].groupby("matrix")["t"].min() / t_all).dropna()
            r0[f"{name}: geomean"] = stats.geomean(r)
            r0[f"{name}: helps (>0.5%)"] = int((r > 1.005).sum())
            r0[f"{name}: max"] = r.max()
        rows.append(r0)
    d = pd.DataFrame(rows)
    f.files.append(fw.table(d, "T8_option_value", caption="Option value of each optional kernel knob", fmt="{:.3g}"))
    lo, hi = d.iloc[0], d.iloc[-1]
    parts = []
    for name in knobs:
        k = f"{name}: geomean"
        if k in d and np.isfinite(lo.get(k, np.nan)):
            parts.append(f"{name} {lo[k]:.3f}× at N = {int(lo['N'])} (helps {int(lo[name + ': helps (>0.5%)'])} matrices, max {lo[name + ': max']:.2f}×)"
                         + (f", {hi[k]:.3f}× at N = {int(hi['N'])}" if k in hi and np.isfinite(hi[k]) else ""))
            fw.macro("optionValue" + "".join(w.capitalize() for w in name.replace("-", " ").split()), lo[k])
    f.text = ("As options the autotuner keeps only where they win, the knobs are worth (best without ÷ best with): " + "; ".join(parts)
              + ". F12's always-on ratios understate swizzle and split: they cost where they don't help and pay mostly at small N.")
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
        ax.plot(s["threads"], sp, marker="osD^v"[i % 5], color=OURS, alpha=1 - 0.7 * i / max(1, len(mats) - 1), lw=1.4, ms=5,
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
    if len(mats) > 6:  # the full campaign scales 12 matrices: legend beside the plot, not over it
        fig.set_size_inches(6.4, 3.4)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.5, frameon=False)
    else:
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
    fw.macro("cpuSpeedupSixteen", stats.geomean(d["speedup_16t"]), "{:.1f}")
    fw.macro("mklVsOmp", stats.geomean(d["t_omp_best"] / d["t_mkl"]))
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
    fw.macro("coldCostFits", stats.geomean(fits))
    if len(big):
        fw.macro("coldCostBig", stats.geomean(big))
    if sp:
        fw.macro("tunedVsCusparseWarmSet", gw)
        fw.macro("tunedVsCusparseCold", gc)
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
    fw.macro("launchOverheadUs", d["overhead_us"].median())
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
        fw.macro("energyRatio", stats.geomean(r))
        txt.append(f"ours-best vs best cuSPARSE: {stats.geomean(r):.2f}× the work per joule ({len(r)} (matrix, N))")
    pw = g["power_w"].dropna()
    # NVML's clock average over a run of a few µs is mostly idle time (a 180 MHz reading on an 8 µs kernel
    # whose time matches its 2.7 GHz twins, D-151): take clock statistics from calls of at least 50 µs
    clk = g.loc[g["t"] >= 0.05, "sm_clock"].dropna()
    txt.append(f"board power {pw.median():.0f} W median (max {pw.max():.0f}), SM clock {clk.median():.0f} MHz median "
               f"(min {clk.min():.0f}; calls ≥ 50 µs, shorter ones are too brief for NVML's clock sample)")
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


# ------------------------------------------------------------------ sub-warp mapping at small N (I-13)
def f26_subwarp(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F26", "Small N: packing 2–4 rows into a warp (sub-warp mapping)")
    if "sp_subwarp" not in gt or gt["sp_subwarp"].notna().sum() == 0:
        f.skipped = "no sub-warp configs measured (autotune at N <= 32)"
        return f
    d = gt.dropna(subset=["sp_subwarp"]).copy()
    d["full_vs_cs"] = d["t_cusparse_best"] / d["t_tuned_fullwarp"] if "t_cusparse_best" in d else np.nan
    d["best_vs_cs"] = d["t_cusparse_best"] / np.minimum(d["t_tuned_fullwarp"], d["t_tuned_sub"])
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for n, marker in ((16, "o"), (32, "s")):
        s = d[d["N"] == n]
        if len(s):
            ax.scatter(s["mean_deg"] if "mean_deg" in s else np.arange(len(s)), s["sp_subwarp"], s=16, marker=marker,
                       color=OURS if n == 16 else EXTRA, alpha=0.75, label=f"N = {n}", edgecolors="none")
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean degree")
    ax.set_ylabel("best sub-warp ÷ best full-warp")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F26_subwarp", d[["matrix", "N", "t_tuned_fullwarp", "t_tuned_sub", "sp_subwarp", "full_vs_cs", "best_vs_cs"]]))
    parts = []
    for n in (16, 32):
        s = d[d["N"] == n]
        if len(s):
            g = stats.geomean(np.maximum(s["sp_subwarp"], 1.0))  # the autotuner keeps whichever is faster
            parts.append(f"N = {n}: best-of-both vs full-warp only {g:.2f}× geomean (sub-warp wins on "
                         f"{(s['sp_subwarp'] > 1).mean() * 100:.0f}% of {len(s)} matrices, max {s['sp_subwarp'].max():.2f}×); "
                         f"vs best cuSPARSE {stats.geomean(s['full_vs_cs'].dropna()):.2f}× → {stats.geomean(s['best_vs_cs'].dropna()):.2f}×")
            fw.macro(f"subwarpGainN{'Sixteen' if n == 16 else 'ThirtyTwo'}", g)
    f.text = "; ".join(parts) + ". Short rows leave most of a 32-lane warp idle at small N; 16 or 8 lanes per row fill it."
    return f


# ------------------------------------------------------------------ preprocessing break-even (I-15)
GCN_CALLS = 800  # SpMM calls in a GCN training run: 200 epochs x 2 layers x (forward + backward)


def _breakeven(pre_ms: pd.Series, t_with: pd.Series, t_without: pd.Series) -> pd.Series:
    """Calls after which a one-off preprocessing cost is paid back (inf if the method is not faster)."""
    gain = t_without - t_with
    return pd.Series(np.where(gain > 0, pre_ms / gain.where(gain > 0), np.inf), index=pre_ms.index)


def f22_breakeven(pg: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F22", "Preprocessing break-even: after how many calls does setup work pay off?")
    parts = []
    if {"t_tuned_sw", "t_tuned_nosw", "swizzle_preprocess_ms"} <= set(gt.columns):
        d = gt.dropna(subset=["t_tuned_sw", "t_tuned_nosw", "swizzle_preprocess_ms"])
        if len(d):
            parts.append(pd.DataFrame({"matrix": d["matrix"], "N": d["N"], "method": "row swizzle (vs ours, unsorted)",
                                       "pre_ms": d["swizzle_preprocess_ms"],
                                       "calls": _breakeven(d["swizzle_preprocess_ms"], d["t_tuned_sw"], d["t_tuned_nosw"])}))
    if {"t_tuned_sp", "t_tuned_nosw", "split_preprocess_ms"} <= set(gt.columns):
        d = gt.dropna(subset=["t_tuned_sp", "t_tuned_nosw", "split_preprocess_ms"])
        if len(d):
            parts.append(pd.DataFrame({"matrix": d["matrix"], "N": d["N"], "method": "long-row split (vs ours, unsplit)",
                                       "pre_ms": d["split_preprocess_ms"],
                                       "calls": _breakeven(d["split_preprocess_ms"], d["t_tuned_sp"], d["t_tuned_nosw"])}))
    a3 = pg[pg["variant"] == "cusparse_csr_alg3"][["matrix", "N", "t", "preprocess_ms"]].rename(columns={"t": "t_alg3"})
    if len(a3) and "t_tuned" in gt:
        other = pg[pg["variant"].str.startswith("cusparse") & (pg["variant"] != "cusparse_csr_alg3")]
        other = other.groupby(["matrix", "N"], as_index=False)["t"].min().rename(columns={"t": "t_cs_other"})
        d = a3.merge(other, on=["matrix", "N"]).merge(gt[["matrix", "N", "t_tuned"]], on=["matrix", "N"])
        d = d.dropna(subset=["preprocess_ms"])
        if len(d):
            parts.append(pd.DataFrame({"matrix": d["matrix"], "N": d["N"], "method": "cuSPARSE ALG3 (vs other cuSPARSE)",
                                       "pre_ms": d["preprocess_ms"], "calls": _breakeven(d["preprocess_ms"], d["t_alg3"], d["t_cs_other"])}))
            parts.append(pd.DataFrame({"matrix": d["matrix"], "N": d["N"], "method": "cuSPARSE ALG3 (vs ours, tuned)",
                                       "pre_ms": d["preprocess_ms"], "calls": _breakeven(d["preprocess_ms"], d["t_alg3"], d["t_tuned"])}))
    if not parts:
        f.skipped = "needs swizzle rows (X2) or cuSPARSE ALG3 rows with preprocessing time"
        return f
    d = pd.concat(parts, ignore_index=True)
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    styles = {"row swizzle (vs ours, unsorted)": (OURS, "-"), "long-row split (vs ours, unsplit)": (OURS, "--"),
              "cuSPARSE ALG3 (vs other cuSPARSE)": (CUSPARSE, "-"),
              "cuSPARSE ALG3 (vs ours, tuned)": (CUSPARSE, "--")}
    for method, g in d.groupby("method", sort=False):
        v = np.sort(g["calls"].replace(np.inf, np.nan).dropna().clip(lower=0.1).values)
        color, ls = styles.get(method, (INK2, "-"))
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(g), where="post", color=color, ls=ls, lw=1.6, label=method)
    ax.axvline(GCN_CALLS, color=INK2, lw=1, ls="--")
    ax.text(GCN_CALLS * 1.1, 0.03, "GCN training run", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("calls to repay the preprocessing")
    ax.set_ylabel("share of (matrix, N) repaid")
    ax.legend(fontsize=6.5, loc="upper left")
    f.files.append(fw.save(fig, "F22_breakeven", d))
    txt = []
    for method, g in d.groupby("method", sort=False):
        never = np.isinf(g["calls"]).mean()
        within = (g["calls"] <= GCN_CALLS).mean()
        med = g["calls"][np.isfinite(g["calls"])].median()
        tag = {"row swizzle (vs ours, unsorted)": "Swizzle", "long-row split (vs ours, unsplit)": "Split",
               "cuSPARSE ALG3 (vs other cuSPARSE)": "AlgThree",
               "cuSPARSE ALG3 (vs ours, tuned)": "AlgThreeVsOurs"}.get(method, "Other")
        fw.macro("neverFaster" + tag, never * 100, "{:.0f}")
        fw.macro("repaidInGcn" + tag, within * 100, "{:.0f}")
        txt.append(f"{method}: never faster in {never * 100:.0f}% of {len(g)} cases, repaid within a {GCN_CALLS}-call GCN run in "
                   f"{within * 100:.0f}% (median {med:.0f} calls when it pays)")
    f.text = "; ".join(txt) + "."
    return f


# ------------------------------------------------------------------ analytical traffic model (I-8)
def f23_model(nc: pd.DataFrame, data_root: str, fw: FigureWriter, l2_bytes: float = L2_BYTES) -> Finding:
    from . import model
    f = Finding("F23", "An analytical traffic model: load sectors exactly, DRAM from the B column slice")
    if nc.empty:
        f.skipped = "no ncu CSVs yet (X6)"
        return f
    if not data_root or not os.path.isdir(data_root):
        f.skipped = f"matrix files not found under {data_root!r} (--data)"
        return f
    v = model.validate(nc, data_root)
    v = v.dropna(subset=["meas_sectors"]) if len(v) else v
    if v.empty:
        f.skipped = "no profiled calls of our or the authors' kernels with matching matrix files"
        return f
    v["legacy"] = v["variant"].str.startswith("legacy")
    v["dram_over_compulsory"] = v["dram_read_bytes"] / v["compulsory_read_bytes"]
    v["slice_over_l2"] = v["slice_bytes"] / l2_bytes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for leg, color, lab in ((False, OURS, "ours"), (True, PAPER, "authors")):
        s = v[v["legacy"] == leg]
        a1.scatter(s["pred_sectors"], s["meas_sectors"], s=12, color=color, alpha=0.7, label=lab, edgecolors="none")
        a2.scatter(s["slice_over_l2"], s["dram_over_compulsory"], s=12, color=color, alpha=0.7, label=lab, edgecolors="none")
    lim = [v[["pred_sectors", "meas_sectors"]].min().min() * 0.8, v[["pred_sectors", "meas_sectors"]].max().max() * 1.2]
    a1.plot(lim, lim, color=INK2, lw=1, ls="--")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("predicted load sectors"); a1.set_ylabel("measured (Nsight Compute)")
    a1.set_title("(a) L1→L2 sectors", fontsize=9)
    a2.axvline(1, color=INK2, lw=1, ls="--"); a2.axhline(1, color=INK2, lw=0.8)
    a2.set_xscale("log")
    a2.set_xlabel("B column slice (K × 32·CF·VEC floats) ÷ L2"); a2.set_ylabel("DRAM read ÷ compulsory")
    a2.set_title("(b) DRAM traffic", fontsize=9)
    a1.legend(fontsize=7)
    fig.tight_layout()
    f.files.append(fw.save(fig, "F23_traffic_model", v))
    err = v["rel_err"].abs()
    fits = v[v["slice_over_l2"] <= 1]["dram_over_compulsory"]
    spill = v[v["slice_over_l2"] > 1]["dram_over_compulsory"]
    # the authors' naive kernel at N = 16 packs two rows into a warp; the model is a lower bound there (D-151)
    packed = (v["variant"] == "legacy0") & (v["N"] <= 16)
    rest = err[~packed]
    fw.macro("modelMaxErrPct", err.max() * 100, "{:.2f}")
    fw.macro("modelMaxErrPctUnpacked", rest.max() * 100 if len(rest) else float("nan"), "{:.2f}")
    fw.macro("modelCalls", str(len(v)))
    f.text = (f"Predicted global-load sectors match Nsight Compute on {len(v)} profiled calls of our and the authors' kernels "
              f"(median error {err.median() * 100:.2f}%, max {err.max() * 100:.2f}%), from the matrix structure alone. "
              + ((f"It is exact on every other call; " if rest.max() < 5e-5 else f"Elsewhere the error is at most {rest.max() * 100:.2f}%; ")
                 + f"the errors are the authors' naive kernel at N = 16 ({int(packed.sum())} calls, max {err[packed].max() * 100:.2f}%), "
                 "which packs two rows into one warp, so the model is a lower bound there. " if packed.any() else "")
              + f"DRAM reads are {stats.geomean(fits):.2f}× the compulsory minimum when the B column slice fits in L2 "
              f"({len(fits)} calls) and {stats.geomean(spill) if len(spill) else float('nan'):.2f}× when it does not ({len(spill)}): "
              "the column blocking is an implicit L2 tiling of B, and coarsening (larger CF) widens the slice.")
    return f


# ------------------------------------------------------------------ warp timelines (I-10)
def f24_timelines(raw_root: str, feats, fw: FigureWriter, max_pairs: int = 3) -> Finding:
    from matplotlib.collections import LineCollection
    from . import trace
    f = Finding("F24", "Warp timelines: where the load imbalance is, and what row swizzle does to it")
    t = load.load_traces(raw_root)
    if t.empty:
        f.skipped = "no .trace files (X16: bench_gpu --trace)"
        return f
    t = t[(t["kind"] == 0) & ~t["variant"].str.contains("_mp")]  # row traces only; merge traces go to F24b
    if t.empty:
        f.skipped = "no row-split .trace files (only merge-path traces)"
        return f
    pairs = t.pivot_table(index=["matrix", "variant", "N"], columns="sw",
                          values=["makespan_us", "tail_share", "longest_warp_share", "longest_row"])
    pairs = pairs.dropna()
    if pairs.empty:
        f.skipped = "no unsorted/swizzled trace pairs"
        return f
    s = pairs.reset_index()
    s.columns = ["_".join(str(x) for x in c if str(x) != "").replace("_share_", "_").replace("_us_", "_") for c in s.columns]
    s = s.rename(columns={"makespan_0": "makespan_sw0", "makespan_1": "makespan_sw1", "tail_0": "tail_sw0",
                          "tail_1": "tail_sw1", "longest_warp_0": "longest_warp_sw0", "longest_warp_1": "longest_warp_sw1",
                          "longest_row_0": "longest_row"}).drop(columns=["longest_row_1"], errors="ignore")
    s["cov"] = s["matrix"].map(feats["cov"]) if "cov" in feats else np.nan
    s["swizzle_speedup"] = s["makespan_sw0"] / s["makespan_sw1"]
    s = s.sort_values("cov")
    show = pd.concat([s.head(1), s.tail(max_pairs - 1)]).drop_duplicates(["matrix"]).head(max_pairs)
    fig, axes = plt.subplots(len(show), 2, figsize=(7.0, 1.9 * len(show)), squeeze=False, sharey="row")
    cmap = plt.get_cmap(SEQ)
    for i, r in enumerate(show.itertuples()):
        paths = t[(t["matrix"] == r.matrix) & (t["variant"] == r.variant) & (t["N"] == r.N)].set_index("sw")["path"]
        spans = [trace.read(paths[sw])[1] for sw in (0, 1)]
        tmax = max(int(x["t1"].max()) - int(x["t0"].min()) for x in spans)  # same axis for both panels
        lmax = max(int(x["len"].max()) for x in spans) + 1
        for j, rec in enumerate(spans):
            ax = axes[i][j]
            t0 = int(rec["t0"].min())  # each launch from its own start
            slot = pd.Series(np.arange(len(rec))).groupby(rec["sm"]).cumcount().values % 48
            y = rec["sm"] + (slot + 0.5) / 48.0  # mid-slot: a warp at slot 0 of SM 0 must not sit on the axis
            segs = np.stack([np.column_stack([(rec["t0"] - t0) / 1e3, y]), np.column_stack([(rec["t1"] - t0) / 1e3, y])], axis=1)
            col = cmap(0.25 + 0.75 * np.log1p(rec["len"]) / np.log1p(lmax))
            ax.add_collection(LineCollection(segs, colors=col, linewidths=0.6))
            k = int(np.argmax(rec["t1"] - rec["t0"]))  # mark the longest warp: it bounds the kernel
            ax.plot([(int(rec["t0"][k]) - t0) / 1e3, (int(rec["t1"][k]) - t0) / 1e3], [y[k], y[k]], color=PAPER, lw=1.6)
            ax.set_xlim(0, tmax / 1e3 * 1.02)
            ax.set_ylim(0, rec["sm"].max() + 1)
            ax.grid(False)
            ax.set_title(f"{r.matrix} (CoV {r.cov:.1f}), {'swizzled' if j else 'rows in order'}", fontsize=8)
            if j == 0:
                ax.set_ylabel("SM")
            if i == len(show) - 1:
                ax.set_xlabel("time (µs)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.005, "one line per warp (column block 0); darker blue = longer row; orange = the longest warp",
             ha="center", fontsize=7, color=INK2)
    f.files.append(fw.save(fig, "F24_warp_timelines", s))
    big = s[s["makespan_sw0"] >= 100]  # microsecond kernels are dominated by launch and ramp-up, not imbalance
    worst = (big if len(big) else s).sort_values("tail_sw0").iloc[-1]
    fw.macro("traceWorstTail", worst["tail_sw0"] * 100, "{:.0f}")
    fw.macro("traceSwizzleGain", worst["swizzle_speedup"])
    txt = (f"{len(s)} traced kernels. In the most imbalanced one of at least 100 µs ({worst['matrix']}, "
           f"{worst['makespan_sw0'] / 1e3:.2f} ms), {worst['tail_sw0'] * 100:.0f}% of the kernel is a tail after half the SMs have "
           f"finished; row swizzle leaves {worst['tail_sw1'] * 100:.0f}% and runs {worst['swizzle_speedup']:.2f}× as fast.")
    if worst["longest_warp_sw1"] > 0.5:
        fw.macro("traceLongestRow", str(int(worst["longest_row"])))
        fw.macro("traceLongestShare", worst["longest_warp_sw1"] * 100, "{:.0f}")
        txt += (f" Its longest row ({int(worst['longest_row'])} nonzeros) is one warp's work and alone takes "
                f"{worst['longest_warp_sw1'] * 100:.0f}% of the swizzled kernel: no row order fixes that, only splitting long rows.")
    f.text = txt + (f" Median tail: {s['tail_sw0'].median() * 100:.0f}% unsorted, {s['tail_sw1'].median() * 100:.0f}% swizzled.")
    return f


def f24b_merge_timelines(raw_root: str, feats, fw: FigureWriter, max_pairs: int = 3) -> Finding:
    from matplotlib.collections import LineCollection
    from . import trace
    f = Finding("F24b", "Row split vs merge path, per SM")
    t = load.load_traces(raw_root)
    if t.empty:
        f.skipped = "no .trace files (bench_gpu --trace)"
        return f
    rows = t[(t["kind"] == 0) & (t["sw"] == 0) & ~t["variant"].str.contains("_mp")]
    merge = t[t["kind"] == 1]
    if rows.empty or merge.empty:
        f.skipped = "no matrix traced with both a row-split and a merge-path kernel"
        return f
    pairs = []
    for m in merge.itertuples():
        base = m.variant.split("_sw")[0]  # the row-split twin of the merge config, else any row trace of the cell
        cand = rows[(rows["matrix"] == m.matrix) & (rows["N"] == m.N)]
        same = cand[cand["variant"] == base]
        cand = same if len(same) else cand
        if cand.empty:
            continue
        rs = cand.iloc[0]
        pairs.append({"matrix": m.matrix, "N": m.N, "row_path": rs["path"], "merge_path": m.path, "row_variant": rs["variant"],
                      "merge_variant": m.variant, "makespan_row": rs["makespan_us"], "makespan_merge": m.makespan_us,
                      "tail_row": rs["tail_share"], "tail_merge": m.tail_share, "fix_share": m.fix_share})
    if not pairs:
        f.skipped = "no matrix traced with both a row-split and a merge-path kernel"
        return f
    s = pd.DataFrame(pairs).sort_values(["tail_row", "N"], ascending=False).drop_duplicates("matrix")
    wiki = s[s["matrix"].str.contains("wiki-Talk")].head(1)
    show = pd.concat([wiki, s[~s.index.isin(wiki.index)]]).head(max_pairs).reset_index(drop=True)
    fig, axes = plt.subplots(len(show), 2, figsize=(7.0, 1.9 * len(show)), squeeze=False, sharey="row")
    cmap = plt.get_cmap(SEQ)
    for i, r in enumerate(show.itertuples()):
        spans = [trace.read(r.row_path)[1], trace.read(r.merge_path)[1]]
        tmax = max(int(x["t1"].max()) - int(x["t0"].min()) for x in spans)  # same axis for both panels
        lmax = max(int(x["len"].max()) for x in spans) + 1
        for j, rec in enumerate(spans):
            ax = axes[i][j]
            t0 = int(rec["t0"].min())
            slot = pd.Series(np.arange(len(rec))).groupby(rec["sm"]).cumcount().values % 48
            y = rec["sm"] + (slot + 0.5) / 48.0
            segs = np.stack([np.column_stack([(rec["t0"] - t0) / 1e3, y]), np.column_stack([(rec["t1"] - t0) / 1e3, y])], axis=1)
            col = cmap(0.25 + 0.75 * np.log1p(rec["len"]) / np.log1p(lmax))
            ax.add_collection(LineCollection(segs, colors=col, linewidths=0.6))
            k = int(np.argmax(rec["t1"] - rec["t0"]))
            ax.plot([(int(rec["t0"][k]) - t0) / 1e3, (int(rec["t1"][k]) - t0) / 1e3], [y[k], y[k]], color=PAPER, lw=1.6)
            ax.set_xlim(0, tmax / 1e3 * 1.02)
            ax.set_ylim(0, rec["sm"].max() + 1)
            ax.grid(False)
            ax.set_title(f"{r.matrix}, N = {r.N}, {'merge path' if j else 'rows in order'}", fontsize=8)
            if j == 0:
                ax.set_ylabel("SM")
            if i == len(show) - 1:
                ax.set_xlabel("time (µs)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.005, "one line per warp (column block 0); darker blue = more work; orange = the longest warp",
             ha="center", fontsize=7, color=INK2)
    f.files.append(fw.save(fig, "F24b_row_vs_merge_timelines", s))
    parts = [f"{r.matrix} (N = {r.N}): rows {r.makespan_row:.0f} µs with a {r.tail_row * 100:.0f}% tail, merge path "
             f"{r.makespan_merge:.0f} µs with a {r.tail_merge * 100:.0f}% tail, {r.fix_share * 100:.1f}% of merge warp time in the fix-up"
             for r in show.itertuples()]
    f.text = f"{len(s)} matrices traced with both kernels. " + "; ".join(parts) + "."
    return f


# ------------------------------------------------------------------ locality (I-9, X14)
ORDERS = ["original", "random", "degree", "rcm"]


def f25_locality(df_dev: pd.DataFrame, feats, fw: FigureWriter) -> Finding:
    f = Finding("F25", "H5: does vertex order matter on a big-L2 GPU?")
    df_dev = load.fp32_sum(df_dev)  # the original numbering also has X17's fp16 rows
    loc = df_dev[df_dev["matrix"].astype(str).str.contains("@", regex=False)]
    if loc.empty:
        f.skipped = "no relabeled matrices measured (X14)"
        return f
    bases = sorted({m.split("@")[0] for m in loc["matrix"]})
    d = df_dev[df_dev["matrix"].astype(str).str.split("@").str[0].isin(bases)]
    t = derive.gpu_table(d)
    if t.empty or "t_tuned" not in t:
        f.skipped = "no tuned rows for the relabeled matrices"
        return f
    t["base"] = t["matrix"].str.split("@").str[0]
    t["order"] = t["matrix"].map(lambda m: m.split("@")[1] if "@" in m else "original")
    n = 512 if (t["N"] == 512).any() else int(t["N"].max())
    t = t[t["N"] == n]
    piv = t.pivot_table(index="base", columns="order", values=["t_tuned", "t_cusparse_best"])
    rows = []
    for o in ORDERS[1:]:
        for impl in ("t_tuned", "t_cusparse_best"):
            if (impl, o) in piv and (impl, "original") in piv:
                sp = (piv[(impl, "original")] / piv[(impl, o)]).dropna()
                for b, v in sp.items():
                    rows.append({"base": b, "order": o, "impl": "ours, tuned" if impl == "t_tuned" else "best cuSPARSE", "speedup": v})
    r = pd.DataFrame(rows)
    if r.empty:
        f.skipped = "no matrix measured in both original and relabeled order"
        return f
    if "reuse32" in feats:
        r["d_reuse32"] = [feats["reuse32"].get(f"{b}@{o}", np.nan) - feats["reuse32"].get(b, np.nan) for b, o in zip(r["base"], r["order"])]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    xs = {o: k for k, o in enumerate(ORDERS[1:])}
    for (impl, color, dx) in (("ours, tuned", OURS, -0.12), ("best cuSPARSE", CUSPARSE, 0.12)):
        s = r[r["impl"] == impl]
        if s.empty:
            continue
        ax.scatter([xs[o] + dx for o in s["order"]], s["speedup"], s=10, color=color, alpha=0.45, edgecolors="none")
        gm = s.groupby("order")["speedup"].apply(stats.geomean)
        ax.scatter([xs[o] + dx for o in gm.index], gm.values, s=46, marker="D", color=color, label=f"{impl} (geomean)", edgecolors="white", linewidths=1)
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(["random", "degree-sorted", "RCM"])
    ax.set_ylabel(f"speedup vs original order (N = {n})")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F25_locality", r))
    gm = r.groupby(["impl", "order"])["speedup"].apply(stats.geomean)
    parts = [f"{o}: ours {gm.get(('ours, tuned', o), np.nan):.2f}×, cuSPARSE {gm.get(('best cuSPARSE', o), np.nan):.2f}×" for o in ORDERS[1:]]
    for o in ORDERS[1:]:
        fw.macro("locality" + o.title() + "Ours", gm.get(("ours, tuned", o), np.nan))
    txt = f"{len(bases)} graphs, geomean speedup over the original numbering at N = {n} — " + "; ".join(parts) + "."
    if "d_reuse32" in r:
        rho, p, k = stats.spearman(r[r["impl"] == "ours, tuned"]["d_reuse32"], r[r["impl"] == "ours, tuned"]["speedup"])
        txt += f" Speedup vs change in 32-row B reuse: Spearman ρ = {rho:.2f} (n = {k})."
    f.text = txt
    return f


# ------------------------------------------------------------------ half precision (I-18, X17)
def _half_table(d16: pd.DataFrame, d32: pd.DataFrame) -> pd.DataFrame:
    t16, t32 = derive.gpu_table(d16), derive.gpu_table(d32)
    cols = ["matrix", "N", "t_tuned", "t_cusparse_best"]
    m = t16[[c for c in cols if c in t16]].merge(t32[[c for c in cols if c in t32]], on=["matrix", "N"], suffixes=("_16", "_32"))
    m["ours_16_vs_32"] = m["t_tuned_32"] / m["t_tuned_16"]
    m["cs_16_vs_32"] = m["t_cusparse_best_32"] / m["t_cusparse_best_16"]
    m["ours_vs_cs_16"] = m["t_cusparse_best_16"] / m["t_tuned_16"]
    return m


def f27_fp16(df_dev: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F27", "Half-precision features: fp16 / bf16 B and C, fp32 accumulation")
    v = df_dev["variant"].astype(str)
    # fp16 and bf16 kept apart: "f16" is also a substring of "bf16" (the final campaign has both, fin_F27 / fin_F27b)
    is_bf = v.str.contains("bf16", regex=False)
    is_f16 = v.str.contains("f16", regex=False) & ~is_bf
    if not is_f16.any() and not is_bf.any():
        f.skipped = "no fp16 / bf16 rows (X17, bench_gpu --precision f16 / bf16)"
        return f
    d32 = df_dev[~is_f16 & ~is_bf & ~df_dev["matrix"].astype(str).str.contains("@", regex=False)]
    texts = []
    for tag, mask, fname, macro in (("fp16", is_f16, "F27_fp16", "fpSixteen"), ("bf16", is_bf, "F27_bf16", "bfSixteen")):
        d16 = df_dev[mask]
        if d16.empty:
            continue
        m = _half_table(d16, d32)
        if m.empty:
            continue
        fig, ax = plt.subplots(figsize=(3.8, 2.8))
        for col, color, ls, lab in (("ours_16_vs_32", OURS, "-", f"ours: {tag} ÷ fp32 time"),
                                    ("cs_16_vs_32", CUSPARSE, "-", f"cuSPARSE: {tag} ÷ fp32"),
                                    ("ours_vs_cs_16", OURS, "--", f"{tag}: ours vs cuSPARSE")):
            gm = m.groupby("N")[col].apply(lambda x: stats.geomean(x.dropna()))
            ax.plot(gm.index, gm.values, marker="o", color=color, ls=ls, label=lab)
        ax.axhline(1, color=INK2, lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N (feature width)")
        ax.set_ylabel("speedup (geomean)")
        ax.legend(fontsize=7)
        f.files.append(fw.save(fig, fname, m))
        n = int(m["N"].max())
        s_ = m[m["N"] == n]
        fw.macro(f"{macro}OursGain", stats.geomean(s_["ours_16_vs_32"].dropna()))
        fw.macro(f"{macro}VsCusparse", stats.geomean(s_["ours_vs_cs_16"].dropna()))
        texts.append(f"{tag} at N = {n} over {len(s_)} matrices: our kernel {stats.geomean(s_['ours_16_vs_32'].dropna()):.2f}× "
                     f"faster than fp32 (cuSPARSE {stats.geomean(s_['cs_16_vs_32'].dropna()):.2f}×), ours vs best cuSPARSE in "
                     f"{tag} {stats.geomean(s_['ours_vs_cs_16'].dropna()):.2f}×; all {int(d16['valid'].sum())} of {len(d16)} "
                     f"{tag} rows valid")
    if not texts:
        f.skipped = "no (matrix, N) measured in both precisions"
        return f
    f.text = ("; ".join(texts) + ". Half of B's bytes is the whole gain on a bandwidth-bound kernel. Validation is against the "
              "rounded B with tolerance 1.5e-3·Σ|a·b| on top of the fp32 bound (rounding of C and, for cuSPARSE, of A); the "
              "per-row max relative error is not a useful accuracy measure here (outputs near zero underflow).")
    return f


# ------------------------------------------------------------------ SM-count scaling (I-12, X15)
def f28_sm_scaling(df: pd.DataFrame, gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F28", "GPU strong scaling: the same kernel on 8 to 36 SMs (green contexts)")
    d = df[df["valid"] & (df["backend"] == "gpu") & df["timing_mode"].astype(str).str.match(r"sm\d+$")].copy()
    if d.empty:
        f.skipped = "no SM-partition rows (X15, bench_gpu --sm-counts)"
        return f
    d["sms"] = d["timing_mode"].str[2:].astype(int)
    best = gt.set_index(["matrix", "N"])["tuned"].to_dict() if "tuned" in gt else {}
    d["role"] = ["cuSPARSE" if v.startswith("cusparse") else "ours, best" if v == best.get((m, n)) else ""
                 for v, m, n in zip(d["variant"], d["matrix"], d["N"])]
    d = d[d["role"] != ""]
    t = d.groupby(["role", "matrix", "N", "sms"])["time_ms_med"].min().reset_index()
    lo = int(t["sms"].min())
    t = t.merge(t[t["sms"] == lo][["role", "matrix", "N", "time_ms_med"]].rename(columns={"time_ms_med": "t_lo"}),
                on=["role", "matrix", "N"])
    t["speedup"] = t["t_lo"] / t["time_ms_med"]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    for role, color in (("ours, best", OURS), ("cuSPARSE", CUSPARSE)):
        gm = t[t["role"] == role].groupby("sms")["speedup"].apply(stats.geomean)
        if len(gm):
            ax.plot(gm.index, gm.values, marker="o", color=color, label=role)
    xs = sorted(t["sms"].unique())
    ax.plot(xs, [x / lo for x in xs], color=INK2, ls="--", lw=1, label="linear")
    ax.set_xlabel("SMs")
    ax.set_ylabel(f"speedup over {lo} SMs (geomean)")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F28_sm_scaling", t))
    top = int(max(xs))
    g = t[(t["role"] == "ours, best") & (t["sms"] == top)]["speedup"]
    eff = stats.geomean(g) / (top / lo) if len(g) else np.nan
    half = t[(t["role"] == "ours, best")].groupby("sms")["speedup"].apply(stats.geomean)
    sat = next((int(k) for k, v in half.items() if v >= 0.9 * half.max()), top)
    fw.macro("smScalingEfficiency", eff * 100, "{:.0f}")
    rel = t.pivot_table(index=["matrix", "N", "sms"], columns="role", values="time_ms_med")
    ratio = (rel["cuSPARSE"] / rel["ours, best"]).dropna().groupby(level="sms").apply(stats.geomean) \
        if {"cuSPARSE", "ours, best"} <= set(rel.columns) else pd.Series(dtype=float)
    cs = t[(t["role"] == "cuSPARSE") & (t["sms"] == top)]["speedup"]
    txt = (f"From {lo} to {top} SMs our best kernel speeds up {stats.geomean(g):.2f}× (geomean over {g.size} (matrix, N); linear "
           f"would be {top / lo:.1f}×, {eff * 100:.0f}% parallel efficiency), reaching 90% of its full-GPU speed at {sat} SMs")
    if len(cs):
        txt += f"; cuSPARSE speeds up only {stats.geomean(cs):.2f}× and flattens early"
    if len(ratio):
        txt += (f". Ours vs cuSPARSE goes from {ratio.iloc[0]:.2f}× at {int(ratio.index[0])} SMs to {ratio.iloc[-1]:.2f}× at "
                f"{int(ratio.index[-1])}: cuSPARSE reaches its limit with few SMs, our kernel needs many resident warps "
                "to hide memory latency, so it gains from every SM")
        fw.macro("smRatioLow", ratio.iloc[0])
        fw.macro("smRatioHigh", ratio.iloc[-1])
    f.text = txt + ". The GPU counterpart of the CPU thread-scaling plot (F9)."
    return f


# ------------------------------------------------------------------ cross-generation (X13)
GENERATIONS = [  # name substring, label, architecture, L2 MB (datasheets)
    ("P4000", "P4000", "Pascal", 2), ("2080", "2080 SUPER", "Turing", 4), ("A4000", "A4000", "Ampere", 4),
    ("4060", "4060 Ti", "Ada", 32), ("5060", "5060 Ti", "Blackwell", 32)]


def f21_crossgen(df_all: pd.DataFrame, fw: FigureWriter, n: int = 512) -> Finding:
    f = Finding("F21", f"Across five GPU generations: do the paper's claims hold? (N = {n})")
    if "device" not in df_all:
        f.skipped = "no device column"
        return f
    g = load.fp32_sum(df_all[(df_all["backend"] == "gpu") & df_all["valid"]])  # X17's fp16 rows would win "best"
    tabs = {}
    for sub, label, arch, l2 in GENERATIONS:
        d = g[g["device"].astype(str).str.contains(sub, regex=False)]
        if d.empty:
            continue
        t = derive.gpu_table(d)
        if not t.empty:
            tabs[label] = (arch, l2, t[t["N"] == n])
    if len(tabs) < 2:
        f.skipped = "needs rows from at least two GPU models (X13)"
        return f
    common = set.intersection(*(set(t["matrix"]) for _, _, t in tabs.values()))
    if not common:
        f.skipped = "no matrix measured on every GPU"
        return f
    rows = []
    for label, (arch, l2, t) in tabs.items():
        t = t[t["matrix"].isin(common)]
        r = {"gpu": label, "arch": arch, "l2_mb": l2, "matrices": len(t)}
        for col, key in (("sp_legacy2_vs_cusparse", "authors_cf2_vs_cusparse"), ("sp_tuned_vs_cusparse", "tuned_vs_cusparse"),
                         ("sp_legacy_crc_vs_naive", "authors_crc_vs_naive"), ("sp_tuned_vs_legacy2", "tuned_vs_authors")):
            v = t[col].dropna() if col in t else pd.Series(dtype=float)
            g_, lo, hi = stats.geomean_ci(v) if len(v) >= 3 else (stats.geomean(v) if len(v) else np.nan, np.nan, np.nan)
            r[key], r[key + "_lo"], r[key + "_hi"] = g_, lo, hi
        if "tuned_cf" in t:
            r["share_best_cf1"] = float((t["tuned_cf"] == 1).mean()) if len(t) else np.nan
        rows.append(r)
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    x = np.arange(len(d))
    w = 0.38
    for k, (col, color, lab) in enumerate((("authors_cf2_vs_cusparse", PAPER, "authors' CF 2"), ("tuned_vs_cusparse", OURS, "ours, tuned"))):
        vals = d[col].values
        ax.bar(x + (k - 0.5) * w, vals, width=w - 0.04, color=color, label=lab)
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n{b}, {c} MB L2" for a, b, c in zip(d["gpu"], d["arch"], d["l2_mb"])], fontsize=6.5)
    ax.set_ylabel("speedup vs best cuSPARSE")
    ax.legend(fontsize=7)
    f.files.append(fw.save(fig, "F21_cross_generation", d))
    f.files.append(fw.table(d, "T7_cross_generation", caption=f"Geomean speedups by GPU generation, N = {n}, {len(common)} matrices"))
    for r in d.itertuples():
        tag = "".join(ch for ch in r.gpu.title() if ch.isalpha())
        fw.macro("xgenAuthors" + tag, r.authors_cf2_vs_cusparse)
        fw.macro("xgenTuned" + tag, r.tuned_vs_cusparse)
    parts = [f"{r.gpu}: authors' CF 2 {r.authors_cf2_vs_cusparse:.2f}×, tuned {r.tuned_vs_cusparse:.2f}×" for r in d.itertuples()]
    f.text = (f"Geomean speedup over the best cuSPARSE algorithm on the {len(common)} matrices every GPU ran — " + "; ".join(parts)
              + ". The paper reported 1.37–1.43× for its CF 2 kernel on Pascal/Turing (against the older csrmm2). "
              "Where the authors' kernel falls behind on Blackwell (sm_120), the cause is code generation, not the cache: nvcc 12.9 "
              "unrolls its inner loop for sm_61 to sm_89 and not for sm_120 (D-182).")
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
    # why the authors' CRC kernel loses to their naive one on this GPU (D-154): all profiled matrices, N = 512
    cols = {"gpu__time_duration.sum": "time", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "sectors",
            "smsp__inst_executed.sum": "inst", "dram__bytes_op_read.sum": "dram", "l1tex__t_sector_hit_rate.pct": "l1hit",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": "conflicts"}
    if set(cols) <= set(nc.columns):
        q = nc[nc["variant"].isin(["legacy0", "legacy1"]) & (nc["N"] == 512)].rename(columns=cols)
        pv = q.pivot_table(index="matrix", columns="variant", values=list(cols.values()))
        if len(pv) and ("time", "legacy1") in pv and ("time", "legacy0") in pv:
            rat = lambda k: stats.geomean((pv[(k, "legacy1")] / pv[(k, "legacy0")]).dropna())  # noqa: E731
            fw.macro("authorsCrcVsNaiveTime", rat("time"))
            f.text += (f" Over {len(pv)} profiled matrices at N = 512 the authors' CRC kernel is {rat('time'):.2f}× slower than their "
                       f"naive one here, although it loads {rat('sectors'):.2f}× the global sectors and the same DRAM bytes ({rat('dram'):.2f}×): "
                       f"it executes {rat('inst'):.2f}× the instructions (shared-memory staging, syncs, "
                       f"{pv[('conflicts', 'legacy1')].median():.0f} bank conflicts median), while the naive kernel's repeated sparse-row "
                       f"loads already hit in L1 ({pv[('l1hit', 'legacy0')].median():.0f}% vs {pv[('l1hit', 'legacy1')].median():.0f}%). "
                       "The extra instructions are a code-generation effect (D-182): nvcc 12.9 unrolls the authors' loop for "
                       "sm_61 to sm_89 but not for sm_120, so the gap appears only on Blackwell; it is not the L2 doing CRC's job.")
    return f


GPU_SPEC_BW = 448.0  # RTX 5060 Ti datasheet


def measured_gpu_roof(raw_dir: str, part: str = "rtx5060ti16g") -> float | None:
    """D-187: measured DRAM roof = best read-only bandwidth at footprints >= 4x L2 (results/raw/G5)."""
    p = os.path.join(raw_dir, "G5", f"{part}.csv")
    if not os.path.exists(p):
        return None
    g = pd.read_csv(p)
    big = g[(g.kernel == "read") & (g.bytes_per_array >= 4 * g.l2_mb * 2**20)]
    return float(big.best_gbps.max()) if len(big) else None


def f14_roofline(nc: pd.DataFrame, fw: FigureWriter, bw_gbs: float | None = None, peak_gflops: float = 24000.0) -> Finding:
    f = Finding("F14", "Roofline: where each kernel sits (Nsight Compute, base clocks)")
    measured = bw_gbs is not None
    bw_gbs = bw_gbs if measured else GPU_SPEC_BW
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
    ax.plot(x, np.minimum(bw_gbs * x, peak_gflops), color=INK2, lw=1, ls="--",
            label=f"measured DRAM roof ({bw_gbs:.0f} GB/s)" if measured else f"DRAM roof ({bw_gbs:.0f} GB/s, spec)")
    if measured:
        ax.plot(x, np.minimum(GPU_SPEC_BW * x, peak_gflops), color=INK2, lw=0.6, ls=":", label="spec (448 GB/s)")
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
              f"(0.5 if every B read hit DRAM). Median DRAM bandwidth {bw.median():.0f} GB/s, max {bw.max():.0f} of "
              f"{bw_gbs:.0f}{' measured (G5 read-only, D-187; spec 448)' if measured else ' (spec)'}."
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
    if total.sum() > 0:
        fw.macro("shareBestCFOne", 100.0 * total.get(1, 0) / total.sum(), "{:.0f}")
    f.text = "Best CF across all (matrix, N): " + ", ".join(f"CF {int(c)} ×{int(v)}" for c, v in total.items()) + "."
    return f


def f13_selector(df: pd.DataFrame, feats, fw: FigureWriter, raw_root: str = "", gt: pd.DataFrame | None = None) -> Finding:
    from . import selector as S
    f = Finding("F13", "Learned configuration selector: how close to the best configuration?")
    ds = S.build(df, feats)
    if ds.samples["matrix"].nunique() < 6:
        f.skipped = "needs autotune (X2) data on at least 6 matrices"
        return f
    ev = S.evaluate(ds, df)
    h = ev["held"]
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    sel_lab = "learned selector" + (f" ({ev['spec']['k']}-NN)" if ev["spec"]["kind"] == "knn" else f" (tree, depth {ev['spec']['depth']})")
    for k, color, ls, lab in (("selector", OURS, "-", sel_lab), ("knn", EXTRA, "-", f"{S.KNN_K}-NN baseline"),
                              ("model", INK2, "--", "traffic-model rule"), ("paper", PAPER, "-", "paper default")):
        v = np.sort(h[f"q_{k}"].dropna().values) if f"q_{k}" in h else []
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, ls=ls, lw=1.6,
                    label=f"{lab} ({stats.geomean(v):.2f})")
    ax.axvline(ev["ceiling_test"], color=INK2, ls="--", lw=1)
    ax.text(ev["ceiling_test"], 0.02, " portfolio ceiling", fontsize=7, color=INK2, rotation=90, va="bottom")
    ax.set_xlabel("t_best ÷ t_chosen (1 = optimal)")
    ax.set_ylabel("share of held-out (matrix, N)")
    fw.table(ev["lomo"], "T4_selector_lomo")
    with open(os.path.join(fw.tables, "selector_tree.txt"), "w") as fh:
        fh.write(ev["tree_text"])
    online = ""
    import json
    meas = df[df["valid"] & df["variant"].isin(["selector", "rulebook", "auto"]) & df["exp"].astype(str).str.endswith("10")]
    sel = df[df["valid"] & (df["variant"] == "selector")]  # all selector rows: the launcher-cost estimate below
    t_gt = gt.set_index(["matrix", "N"])["t_tuned"] if gt is not None and len(gt) and "t_tuned" in gt else pd.Series(dtype=float)
    t_cu = gt.set_index(["matrix", "N"])["t_cusparse_best"] if gt is not None and len(gt) and "t_cusparse_best" in gt else pd.Series(dtype=float)
    vs_cu = {}
    seen = None  # the models used for these rows, as stamped by bench_gpu into <csv>.meta.jsonl
    for src in meas["source"].unique():
        meta = os.path.join(raw_root, src + ".meta.jsonl")
        if os.path.exists(meta):
            for line in open(meta):
                tr = json.loads(line).get("selector_trained_on")
                if tr is not None:
                    seen = (seen or set()) | set(filter(None, tr.split(",")))
    labels = {"selector": "learned selector", "rulebook": "rulebook", "auto": "auto"}
    parts, curves = [], {}
    for v in ("selector", "rulebook", "auto"):
        mv = meas[meas["variant"] == v]
        if mv.empty:
            continue
        q = pd.Series([t_gt.get((m, int(n)), np.nan) / t for m, n, t in zip(mv["matrix"], mv["N"], mv["time_ms_med"])]).dropna()
        q = q[np.isfinite(q)]
        if q.empty:
            continue
        curves[v] = np.sort(q.values)
        kind = ("unknown provenance" if seen is None else
                "in-sample" if set(mv["matrix"]) & seen else "held-out")
        g = stats.geomean(q)
        fw.macro(v + "Measured", g, "{:.3f}")
        cus = pd.Series([t_cu.get((m, int(n)), np.nan) / t for m, n, t in zip(mv["matrix"], mv["N"], mv["time_ms_med"])]).dropna()
        gc = stats.geomean(cus[np.isfinite(cus)])
        fw.macro(v + "VsCusparse", gc, "{:.2f}")
        vs_cu[v] = gc
        parts.append(f"{labels[v]} {g:.3f} (n = {len(q)}, {kind})")
    if parts:
        online = (" Measured in the kernel launcher (X10/Y10), geomean t_tuned ÷ t_policy: " + "; ".join(parts) + ".")
        if vs_cu:
            online += (" Against best cuSPARSE, geomean t_cusparse_best ÷ t_policy (kernel time across two runs: Y10 policy vs Y2 cuSPARSE): "
                       + "; ".join(f"{labels[v]} {x:.2f}×" for v, x in vs_cu.items()) + ".")
        if "in-sample" in online:
            online += " In-sample: re-run with train_selector.py --model train for a held-out number."
        au = meas[meas["variant"] == "auto"]
        if len(au) and "kernel" in au:
            online += f" auto ran the merge path on {(au['kernel'] == 'merge').mean() * 100:.0f}% of its {len(au)} rows."
        pj = os.path.join(os.path.dirname(os.path.abspath(raw_root)), "analysis", "rulebook", "params.json") if raw_root else ""
        if pj and os.path.exists(pj) and ("auto" in curves or "rulebook" in curves):
            try:
                pr = json.load(open(pj))
                online += " Rulebook constants (R1): " + ", ".join(f"{k} = {pr[k]:.4g}" if isinstance(pr.get(k), (int, float)) else f"{k} = {pr[k]}"
                                                                     for k in ("beta", "nu", "β", "ν") if k in pr) + "."
            except Exception:
                pass
    if "rulebook" in curves:
        ax.step(curves["rulebook"], np.arange(1, len(curves["rulebook"]) + 1) / len(curves["rulebook"]), where="post", color=PAPER,
                ls=":", lw=1.6, label=f"rulebook, measured ({stats.geomean(curves['rulebook']):.2f})")
    if "auto" in curves:
        ax.step(curves["auto"], np.arange(1, len(curves["auto"]) + 1) / len(curves["auto"]), where="post", color=OURS,
                ls="--", lw=1.6, label=f"auto, measured ({stats.geomean(curves['auto']):.2f})")
    if "selector" in curves:
        fw.macro("selectorMeasured", stats.geomean(curves["selector"]), "{:.3f}")
    ax.legend(fontsize=7, loc="upper left")
    f.files.append(fw.save(fig, "F13_selector", h))
    cost = ""
    if len(sel) and "preprocess_ms" in sel and sel["preprocess_ms"].notna().any():
        c = sel["preprocess_ms"].dropna()
        ratio = (sel["preprocess_ms"] / sel["time_ms_med"]).dropna()
        fw.macro("selectorCostMs", c.median(), "{:.3f}")
        cost = (f" Choosing costs {c.median():.3f} ms on the host (features + model, median; {ratio.median():.2f}× one SpMM call), "
                "paid once per graph.")
    for k in ("knn", "model", "fixed"):
        if f"q_{k}" in h:
            fw.macro(k + "HeldOut", stats.geomean(h[f"q_{k}"].dropna()), "{:.3f}")
    fw.macro("selectorHeldOut", stats.geomean(h["q_selector"]), "{:.3f}")
    fw.macro("paperDefaultHeldOut", stats.geomean(h["q_paper"]), "{:.3f}")
    fw.macro("portfolioCeiling", ev["ceiling_test"], "{:.3f}")
    fw.macro("selectorLomo", stats.geomean(ev["lomo"]["q_selector"]), "{:.3f}")
    cv = sorted(ev["cv_scores"], key=lambda x: -x[1])
    best_tree = max((sc for sp, sc in ev["cv_scores"] if sp["kind"] == "tree"), default=np.nan)
    best_knn = max((sc for sp, sc in ev["cv_scores"] if sp["kind"] == "knn"), default=np.nan)
    sel_txt = (f"Deployed model: {S.spec_name(ev['spec'])}, chosen by leave-one-matrix-out CV on the training matrices only "
               f"(best kNN {best_knn:.3f}, best tree {best_tree:.3f}). " if cv else "")
    f.text = (f"Held-out ({len(ev['test'])} matrices, {len(h)} samples), geomean t_best ÷ t_chosen: selector {stats.geomean(h['q_selector']):.3f}, "
              f"{S.KNN_K}-NN baseline {stats.geomean(h['q_knn'].dropna()):.3f}, traffic-model rule {stats.geomean(h['q_model'].dropna()):.3f}, "
              f"paper default {stats.geomean(h['q_paper']):.3f}, best fixed {stats.geomean(h['q_fixed']):.3f}, perfect choice within the "
              f"{len(ev['portfolio'])}-config portfolio {ev['ceiling_test']:.3f}. Leave-one-matrix-out: {stats.geomean(ev['lomo']['q_selector']):.3f}. "
              f"{sel_txt}{online}{cost}")
    return f


def t9_cf_rule(gt: pd.DataFrame, fw: FigureWriter) -> Finding:
    """A two-threshold coarsening-factor rule fitted on the training matrices, scored on the held-out ones."""
    from . import selector as S
    f = Finding("T9", "Held-out coarsening-factor rule (mean degree and CoV thresholds)")
    cfs = (1, 2, 4, 8)
    need = [f"t_best_cf{c}" for c in cfs] + ["mean_deg", "cov", "family"]
    if gt.empty or any(c not in gt for c in need):
        f.skipped = "needs per-CF best times (autotune sweep) and matrix features"
        return f
    d = gt.dropna(subset=[f"t_best_cf{c}" for c in cfs]).copy()
    if d["matrix"].nunique() < 6:
        f.skipped = "needs the CF sweep on at least 6 matrices"
        return f
    train, test = S.split(d)
    inf = np.inf
    deltas, kappas = (2, 4, 8, 16, 32, 64, inf), (1, 2, 4, 8, inf)

    def choose(x, dl, kp, lo, hi):
        cf = np.where(x["mean_deg"].values <= dl, lo, hi)
        return np.where(x["cov"].values > kp, 1, cf)

    def q_of(x, cf):
        col = np.array([cfs.index(int(c)) for c in cf])
        tt = x[[f"t_best_cf{c}" for c in cfs]].values
        return tt.min(axis=1) / tt[np.arange(len(x)), col]

    rows = []
    fmt = lambda v: "∞" if v == inf else f"{v:g}"  # noqa: E731
    for n in sorted(d["N"].unique()):
        tr, te = d[(d["N"] == n) & d["matrix"].isin(train)], d[(d["N"] == n) & d["matrix"].isin(test)]
        if len(tr) < 4 or te.empty:
            continue
        best, key = None, None
        for dl in deltas:
            for kp in kappas:
                for lo in cfs:
                    for hi in cfs:
                        g = stats.geomean(q_of(tr, choose(tr, dl, kp, lo, hi)))
                        simp = ((dl != inf) + (kp != inf), lo + hi)
                        if best is None or g > key[0] + 1e-12 or (abs(g - key[0]) <= 1e-12 and simp < key[1]):
                            best, key = (dl, kp, lo, hi), (g, simp)
        dl, kp, lo, hi = best
        single = max(cfs, key=lambda c: (stats.geomean(q_of(tr, np.full(len(tr), c))), -c))
        cand = (("fitted rule", q_of(te, choose(te, dl, kp, lo, hi)),
                 f"CF = {lo} if mean degree ≤ {fmt(dl)} else {hi}; CF 1 if CoV > {fmt(kp)}"),
                ("fixed CF 2 (paper)", q_of(te, np.full(len(te), 2)), ""),
                (f"best single CF on train (CF {single})", q_of(te, np.full(len(te), single)), ""),
                ("best measured CF", np.ones(len(te)), "per (matrix, N) oracle"))
        for lab, q, par in cand:
            rows.append({"N": int(n), "rule": lab, "geomean_q": stats.geomean(q), "worst_q": float(np.min(q)), "n_heldout": len(te), "parameters": par,
                         "delta": dl if lab == "fitted rule" else np.nan, "kappa": kp if lab == "fitted rule" else np.nan,
                         "c_lo": lo if lab == "fitted rule" else np.nan, "c_hi": hi if lab == "fitted rule" else np.nan})
    if not rows:
        f.skipped = "no N with enough training and held-out matrices"
        return f
    t = pd.DataFrame(rows)
    show = t[["N", "rule", "geomean_q", "worst_q", "n_heldout", "parameters"]]
    f.files.append(fw.table(t.assign(delta=t["delta"].replace(inf, 9999), kappa=t["kappa"].replace(inf, 9999)), "T9_cf_rule"))
    f.table = show

    def line(n):
        r = t[(t["N"] == n)].set_index("rule")
        fit = r.loc["fitted rule"]
        bs = [x for x in r.index if x.startswith("best single")][0]
        return (f"N = {n}: fitted rule {fit['geomean_q']:.3f} (worst {fit['worst_q']:.2f}; {fit['parameters']}), fixed CF 2 {r.loc['fixed CF 2 (paper)', 'geomean_q']:.3f}, "
                f"{bs} {r.loc[bs, 'geomean_q']:.3f}")
    ns = sorted(t["N"].unique())
    fit_big = t[(t["N"] == ns[-1]) & (t["rule"] == "fitted rule")]["geomean_q"].iloc[0]
    fw.macro("cfRuleHeldOutLargestN", fit_big, "{:.3f}")
    f.text = (f"Geomean q = min over CF of t ÷ t_rule on the {int(t['n_heldout'].iloc[0])} held-out matrices (the selector's split), rule fitted per N on the training matrices; "
              f"the best measured CF is 1 by definition. " + line(ns[-1]) + (("; " + line(ns[0])) if len(ns) > 1 else "") + ". All N in tables/T9_cf_rule.csv.")
    return f


def f29_maxagg(mx: pd.DataFrame, fw: FigureWriter) -> Finding:
    f = Finding("F29", "Max aggregation (GraphSAGE max-pool): our kernel vs PyTorch gather + scatter_reduce(amax)")
    if mx.empty:
        f.skipped = "no maxagg results (X11)"
        return f
    mx = mx.assign(**{"pass": mx["pass"].fillna("fwd")}) if "pass" in mx else mx.assign(**{"pass": "fwd"})
    tr = mx[mx["pass"] == "fwd+bwd"].pivot_table(index=["graph", "N"], columns="backend", values="ms_med")
    tr = (tr["torch_scatter_amax"] / tr["ours_max"]).dropna() if {"ours_max", "torch_scatter_amax"} <= set(tr.columns) else pd.Series(dtype=float)
    p = mx[mx["pass"] == "fwd"].pivot_table(index=["graph", "N"], columns="backend", values=["ms_med", "peak_extra_mb"])
    if ("ms_med", "ours_max") not in p or ("ms_med", "torch_scatter_amax") not in p:
        f.skipped = "maxagg results lack a backend"
        return f
    d = pd.DataFrame({"t_ours": p[("ms_med", "ours_max")], "t_torch": p[("ms_med", "torch_scatter_amax")],
                      "mb_ours": p[("peak_extra_mb", "ours_max")], "mb_torch": p[("peak_extra_mb", "torch_scatter_amax")]}).reset_index()
    d = d.merge(mx.groupby("graph")["nnz"].first(), on="graph")
    d["speedup"] = d["t_torch"] / d["t_ours"]
    ok = d.dropna(subset=["speedup"])  # the baseline runs out of memory on the largest (graph, N)
    oom = d[d["t_torch"].isna() & d["t_ours"].notna()]
    order = d.groupby("graph")["nnz"].first().sort_values().index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.3 * len(order) + 1.4), sharey=True)
    y = {g: i for i, g in enumerate(order)}
    ns = sorted(d["N"].unique())
    for k, n in enumerate(ns):
        s = d[d["N"] == n]
        alpha = 0.35 + 0.65 * k / max(1, len(ns) - 1)
        axes[0].scatter(s["speedup"], s["graph"].map(y), color=OURS, alpha=alpha, s=18, zorder=3, label=f"N={int(n)}")
        axes[1].scatter(s["mb_torch"], s["graph"].map(y), color=CUSPARSE, alpha=alpha, s=18, zorder=3,
                        label="PyTorch" if k == len(ns) - 1 else None)
        axes[1].scatter(s["mb_ours"].clip(lower=0.01), s["graph"].map(y), color=OURS, alpha=alpha, s=18, zorder=3, marker="D",
                        label="ours" if k == len(ns) - 1 else None)
    axes[0].axvline(1, color=INK2, lw=1, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("speedup over PyTorch")
    axes[0].set_yticks(range(len(order)), [short(g, 16) for g in order])
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("peak extra GPU memory (MB)")
    axes[1].legend(fontsize=7)
    f.files.append(fw.save(fig, "F29_maxagg", d))
    if ok.empty:
        f.text = "Every baseline run ran out of memory; only our times exist."
        return f
    g = stats.geomean(ok["speedup"])
    mem = stats.geomean((ok["mb_torch"] / ok["mb_ours"].clip(lower=1e-3)).clip(upper=1e6))
    fw.macro("maxAggSpeedup", g)
    fw.macro("maxAggSpeedupMax", ok["speedup"].max())
    f.text = (f"Max aggregation vs PyTorch's gather + scatter_reduce(amax): geomean {g:.2f}× faster over {len(ok)} (graph, N), "
              f"max {ok['speedup'].max():.2f}× ({ok.loc[ok['speedup'].idxmax(), 'graph']}, N = {int(ok.loc[ok['speedup'].idxmax(), 'N'])}). "
              f"PyTorch materialises one message per edge (nnz × N floats); our kernel keeps the running max in registers, "
              f"so its extra memory is only the output (geomean {mem:.0f}× less)"
              + (f"; the baseline ran out of memory on {len(oom)} (graph, N)" if len(oom) else "")
              + ". cuSPARSE has no max-SpMM, so this is the baseline a GNN library would use.")
    if len(tr):
        fw.macro("maxAggTrainSpeedup", stats.geomean(tr))
        f.text += (f" A training step (forward + backward to X) is {stats.geomean(tr):.2f}× faster (geomean over {len(tr)}): our "
                   "backward re-finds each maximum's edge instead of storing per-edge messages.")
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
    fw.macro("gcnEpochSpeedup", stats.geomean(out["epoch_speedup_vs_torch"]))
    fw.macro("gcnEpochSpeedupMax", best["epoch_speedup_vs_torch"], "{:.1f}")
    fw.macro("gcnAggSpeedup", stats.geomean(out["agg_speedup_vs_torch"]))
    f.text = (f"Training epoch vs torch.sparse (cuSPARSE, incl. its backward): geomean {stats.geomean(out['epoch_speedup_vs_torch']):.2f}× faster "
              f"(max {best['epoch_speedup_vs_torch']:.2f}× on {best['graph']}, hidden {int(best['hidden'])}); aggregation alone "
              f"{stats.geomean(out['agg_speedup_vs_torch']):.2f}×; selector vs paper config on aggregation {stats.geomean(out['selector_vs_paper_agg']):.2f}× "
              f"(max {out['selector_vs_paper_agg'].max():.2f}×). Features and labels are random with the real datasets' dimensions.")
    return f
