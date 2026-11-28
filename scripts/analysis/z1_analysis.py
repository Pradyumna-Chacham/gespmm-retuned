"""Z1 analysis (docs/review/GPU.md G1, G2, G3, G4, G12): same-run headline, confirmation shrinkage, cold / graph
timing, clock-flag sensitivity and per-family tables, from results/raw/Z1 (+ results/raw/Y2 for G2).

  .venv/bin/python scripts/analysis/z1_analysis.py   -> results/analysis_z1/{SUMMARY.md, cells.csv}
  EXP=H1 SEARCH=FS HELD=results/campaign/final/sel_train/test_matrices.txt OUT=results/analysis_final/H1 \
    .venv/bin/python scripts/analysis/z1_analysis.py       (final campaign, D-198: same method on H<n> / HP<node>)
  Env: EXP (default Z1), SEARCH (default Y2: the search whose argmin is "confirmed" / the oracle), HELD (held-out
  matrices: a .csv with a matrix column or a .txt with one name per line), OUT. When EXP re-times no search configs
  (the final headline runs don't), G2 reports the cross-run oracle gap (search min ÷ auto) instead.

Definitions (one (matrix, N, timing mode) is a "cell"; every ratio is >1 when the first-named side is faster):
  cus_best   min over the 4 cuSPARSE algorithms in the same process
  auto/selector/rulebook/paper   the deployed policies; paper = CRC at the paper's CF (rpb 8, plain loads), best CF
  confirmed  the Y2-argmin configuration for that (matrix, N), re-timed in Z1 (one draw, no new minimum)
  W/T/L      same-run tie band from ana.stats.tie_threshold (1 % floor, 2 x trial CV)
  held-out   the 27 matrices of results/campaign/nov2026/sel_train/held_out.csv (Z1 used build-arc-seltrain)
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
EXP = os.environ.get("EXP", "Z1")
SEARCH = os.environ.get("SEARCH", "Y2")
HELD = os.environ.get("HELD", os.path.join(REPO, "results/campaign/nov2026/sel_train/held_out.csv"))
OUT = os.path.abspath(os.environ.get("OUT", os.path.join(REPO, "results", "analysis_z1")))
POLICIES = ["auto", "selector", "rulebook"]


def read(exp: str, cols=None) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(RAW, exp, "gpu_*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, usecols=cols) for f in fs], ignore_index=True)
    d = d[d.status == "ok"].copy()
    for c in ("time_ms_med", "time_ms_cv", "N"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def wtl(t_a, cv_a, t_b, cv_b) -> str:
    """W if a is faster than b beyond the same-run tie band."""
    thr = stats.tie_threshold(cv_a, cv_b)
    r = t_b / t_a
    return "W" if r > 1 + thr else ("L" if r < 1 / (1 + thr) else "T")


def cells(z: pd.DataFrame, y2_best: pd.DataFrame) -> pd.DataFrame:
    key = ["matrix", "N", "timing_mode"]
    t = z.pivot_table(index=key, columns="variant", values="time_ms_med", aggfunc="min")
    cv = z.pivot_table(index=key, columns="variant", values="time_ms_cv", aggfunc="max")
    cus = [c for c in t.columns if c.startswith("cusparse")]
    paper = [c for c in t.columns if c.startswith("crc_") and c.endswith("_rpb8_v1_ldg0_sw0")]
    keep = t[cus].notna().any(axis=1) & t[POLICIES].notna().all(axis=1)  # cells where cuSPARSE or a policy OOMed drop out
    print(f"dropped {int((~keep).sum())} cells without cuSPARSE or a policy (OOM)")
    t, cv = t[keep], cv[keep]
    out = pd.DataFrame(index=t.index)
    out["cus_best"] = t[cus].min(axis=1)
    out["cus_best_cv"] = cv[cus].where(t[cus].eq(out["cus_best"], axis=0)).max(axis=1)
    out["cus_alg"] = t[cus].idxmin(axis=1)
    out["paper"] = t[paper].min(axis=1)
    for p in POLICIES:
        out[p] = t[p]
        out[p + "_cv"] = cv[p]
    # tuned-in-Z1 = min over the Y2 best-config list re-timed here (still a minimum, over few configs)
    tuned = [c for c in t.columns if c.startswith("crc_") and c not in paper]
    cfg = tuned + paper
    # the final headline runs (H<n>, HP<node>) re-time no search configs: no tuned / confirmed columns there
    out["tuned_z1"] = t[cfg].min(axis=1) if tuned else np.nan
    out = out.reset_index()
    # confirmation: Y2's argmin config for that (matrix, N), timed once in Z1
    m = out.merge(y2_best, on=["matrix", "N"], how="left")
    conf = []
    for r in m.itertuples():
        v = r.y2_variant
        conf.append(t.at[(r.matrix, r.N, r.timing_mode), v] if tuned and isinstance(v, str) and v in t.columns else np.nan)
    m["confirmed"] = conf
    m["family"] = m.matrix.map(load.family)
    for p in POLICIES:
        m[f"wtl_{p}"] = [wtl(a, ca, b, cb) for a, ca, b, cb in zip(m[p], m[p + "_cv"], m.cus_best, m.cus_best_cv)]
    return m


def y2_argmin(y2: pd.DataFrame) -> pd.DataFrame:
    ours = y2[~y2.variant.str.startswith(("cusparse", "legacy", "naive"))]
    i = ours.groupby(["matrix", "N"]).time_ms_med.idxmin()
    b = ours.loc[i, ["matrix", "N", "variant", "time_ms_med"]].rename(columns={"variant": "y2_variant", "time_ms_med": "y2_tuned"})
    c = y2[y2.variant.str.startswith("cusparse")].groupby(["matrix", "N"]).time_ms_med.min().rename("y2_cus_best")
    return b.merge(c.reset_index(), on=["matrix", "N"])


def table(m: pd.DataFrame, by: str | None, rows=None) -> list[str]:
    hdr = "| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |"
    L = [hdr, "|" + "---|" * 9]
    groups = [("all", m)] if by is None else list(m.groupby(by))
    for g, s in (rows or groups):
        w = s.wtl_auto.value_counts()
        L.append(f"| {g} | {len(s)} | {gmean(s.cus_best / s.auto):.3f} | {w.get('W', 0)}/{w.get('T', 0)}/{w.get('L', 0)} "
                 f"| {gmean(s.cus_best / s.selector):.3f} | {gmean(s.cus_best / s.rulebook):.3f} "
                 f"| {gmean(s.cus_best / s.paper):.3f} | {gmean(s.cus_best / s.tuned_z1):.3f} "
                 f"| {gmean(s.cus_best / s.confirmed):.3f} |")
    return L


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    z = read(EXP)
    y2 = read(SEARCH, cols=lambda c: c in ("matrix", "N", "variant", "time_ms_med", "time_ms_cv", "status", "timing_mode"))
    if "timing_mode" in y2:
        y2 = y2[y2.timing_mode.fillna("warm") == "warm"]  # the search's warm rows are the reference
    hp = HELD if os.path.isabs(HELD) else os.path.join(REPO, HELD)
    held = set(pd.read_csv(hp).matrix) if hp.endswith(".csv") else set(open(hp).read().split())
    yb = y2_argmin(y2)
    m = cells(z, yb)
    m["split"] = np.where(m.matrix.isin(held), "held-out", "in-sample")
    m.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    w = m[m.timing_mode == "warm"]
    L = [f"# {EXP}: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)", "",
         f"{z.matrix.nunique()} matrices, {len(w)} warm cells, commit {z.git_commit.iloc[0]}, "
         f"nodes {', '.join(sorted(z.host.unique()))}. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.", ""]

    L += ["## G1 · same-run headline (warm)", ""] + table(w, None) + [""] + table(w, "split") + [""]

    # G2: shrinkage (needs the search argmin re-timed in EXP); otherwise the cross-run oracle gap
    j = w.merge(yb, on=["matrix", "N"], how="inner", suffixes=("", "_y"))
    if not np.isfinite(j.confirmed).any():
        g = j
        L += [f"## G2 · oracle gap: {SEARCH} search minimum vs {EXP} (warm, cross-run)", "",
              f"- cells in both: {len(g)} of {len(w)}",
              f"- {SEARCH} min ÷ {EXP} auto time: **{gmean(g.y2_tuned / g.auto):.3f}** (1 = auto reaches the search "
              f"optimum; includes cross-run drift)",
              f"- drift control, {SEARCH} ÷ {EXP} cuSPARSE-best: {gmean(g.y2_cus_best / g.cus_best):.3f}",
              f"- drift-corrected oracle gap (auto ÷ search min, ÷ control): "
              f"**{gmean(g.auto / g.y2_tuned) / gmean(g.cus_best / g.y2_cus_best):.3f}**",
              f"- search headline (cuSPARSE ÷ search min, both {SEARCH}): {gmean(g.y2_cus_best / g.y2_tuned):.3f}", ""]
        for sp, gg in g.groupby("split"):
            L.append(f"  - {sp}: {len(gg)} cells, drift-corrected gap "
                     f"{gmean(gg.auto / gg.y2_tuned) / gmean(gg.cus_best / gg.y2_cus_best):.3f}")
        L.append("")
    j = j[np.isfinite(j.confirmed)]
    shrink_cfg = gmean(j.confirmed / j.y2_tuned)
    drift_cus = gmean(j.cus_best / j.y2_cus_best)
    head_y2 = gmean(j.y2_cus_best / j.y2_tuned)
    head_conf = gmean(j.cus_best / j.confirmed)
    if len(j):
        L += [f"## G2 · confirmation of the {SEARCH} search winners (warm)", "",
          f"- cells with the Y2 argmin config present in Z1: {len(j)} of {len(w)}",
          f"- Z1 ÷ Y2 time of the same winning config: **{shrink_cfg:.3f}** (winner's curse + node / day drift)",
          f"- Z1 ÷ Y2 time of cuSPARSE-best (drift control, no selection): {drift_cus:.3f}",
          f"- selection-only shrinkage (config ratio ÷ control): **{shrink_cfg / drift_cus:.3f}**",
          f"- tuned ÷ cuSPARSE headline: Y2 search {head_y2:.3f} → confirmed in one run {head_conf:.3f}", ""]

    # G3: timing modes
    L += ["## G3 · warm vs cold (L2 flushed) vs CUDA graph", "",
          "| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |", "|---|---|---|---|---|---|"]
    for mode, s in m.groupby("timing_mode"):
        v = s.wtl_auto.value_counts()
        L.append(f"| {mode} | {len(s)} | {gmean(s.cus_best / s.auto):.3f} | {v.get('W', 0)}/{v.get('T', 0)}/{v.get('L', 0)} "
                 f"| {gmean(s.cus_best / s.paper):.3f} | {gmean(s.cus_best / s.confirmed):.3f} |")
    p = m.pivot_table(index=["matrix", "N"], columns="timing_mode", values="wtl_auto", aggfunc="first").dropna()
    for mode in ("cold", "graph"):
        if mode in p:
            fl = (p[mode] != p["warm"]).mean()
            L.append(f"\n- auto vs cuSPARSE call changes from warm to {mode} on **{fl:.1%}** of (matrix, N) "
                     f"({(p[mode] != p['warm']).sum()} of {len(p)}); accept rule: report leads with both if > 10 %.")
    for mode in ("cold", "graph"):
        tw = m[m.timing_mode == "warm"].set_index(["matrix", "N"])
        tm = m[m.timing_mode == mode].set_index(["matrix", "N"])
        jj = tw.join(tm, rsuffix="_m", how="inner")
        L.append(f"- {mode} ÷ warm time: auto {gmean(jj.auto_m / jj.auto):.3f}, cuSPARSE-best {gmean(jj.cus_best_m / jj.cus_best):.3f}")
    by_n = m.groupby(["timing_mode", "N"]).apply(lambda s: gmean(s.cus_best / s.auto), include_groups=False).unstack(0)
    L += ["", "auto ÷ cuSPARSE by N:", "", "| N | " + " | ".join(by_n.columns) + " |", "|---|" + "---|" * len(by_n.columns)]
    L += [f"| {n} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for n, r in by_n.iterrows()]
    L.append("")

    # G4: clock flags. The flag is per row, so compare each cell's auto row with its cuSPARSE-best row.
    zw = z[z.timing_mode == "warm"].copy().reset_index(drop=True)
    # bit 0x400 is set on every row of c50 / c51 / c58 (H1) at normal clocks and on no other node: a node setting,
    # not a throttle event, so it is masked out (Z1 has only 0 / 4, unchanged)
    zw["flag"] = (pd.to_numeric(zw.throttle_reasons, errors="coerce").fillna(0).astype("int64") & ~0x400) != 0
    ar = zw[zw.variant == "auto"].set_index(["matrix", "N"])[["flag", "sm_clock_mhz_avg"]]
    cs = zw[zw.variant.str.startswith("cusparse")]
    cr = cs.loc[cs.groupby(["matrix", "N"]).time_ms_med.idxmin()].set_index(["matrix", "N"])[["flag", "sm_clock_mhz_avg"]]
    j = w.set_index(["matrix", "N"]).join(ar.add_suffix("_a")).join(cr.add_suffix("_c"))
    clean = j[~j.flag_a.astype(bool) & ~j.flag_c.astype(bool)]
    lr, lc = np.log(j.cus_best / j.auto), np.log(j.sm_clock_mhz_avg_a / j.sm_clock_mhz_avg_c)
    ok = np.isfinite(lr) & np.isfinite(lc)
    L += ["## G4 · clock / throttle sensitivity (warm)", "",
          f"- rows with a throttle flag: {zw.flag.sum()} of {len(zw)} ({zw.flag.mean():.1%}); values "
          f"{sorted(pd.to_numeric(zw.throttle_reasons, errors='coerce').dropna().unique().tolist())} (4 = SW power cap)",
          f"- SM clock (row averages): {zw.sm_clock_mhz_avg.min():.0f}–{zw.sm_clock_mhz_avg.max():.0f} MHz, "
          f"median {zw.sm_clock_mhz_avg.median():.0f}",
          "", "| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |", "|---|---|---|---|"]
    L += [f"| {fa} | {fc} | {len(g)} | {gmean(g.cus_best / g.auto):.3f} |" for (fa, fc), g in j.groupby(["flag_a", "flag_c"])]
    L += ["",
          f"- all cells {gmean(w.cus_best / w.auto):.4f}; cells with neither row flagged {gmean(clean.cus_best / clean.auto):.4f} "
          f"({len(clean)} cells); accept if they differ by < 1 %",
          f"- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = "
          + " / ".join(f"{v:.3f}" for v in np.exp(np.percentile(lc[ok], [5, 50, 95])))
          + f"; corr(log speed ratio, log clock ratio) = {np.corrcoef(lr[ok], lc[ok])[0, 1]:.2f}",
          f"- clock-normalised bound (time × clock, i.e. as if fully compute-bound): {gmean(np.exp(lr[ok] + lc[ok])):.4f}",
          "", "| family | cells | all | neither flagged (cells) |", "|---|---|---|---|"]
    for f, g in j.groupby("family"):
        c = g[~g.flag_a.astype(bool) & ~g.flag_c.astype(bool)]
        L.append(f"| {f} | {len(g)} | {gmean(g.cus_best / g.auto):.3f} | {gmean(c.cus_best / c.auto):.3f} ({len(c)}) |")
    L.append("")

    # G12: per family, real-only
    real = w[~w.family.isin(["grid", "rmat", "paper_er", "size"])]
    L += ["## G12 · per family (warm)", ""] + table(w, "family") + [""] + table(real, None, rows=[("real graphs only", real)]) + [""]
    L += ["cuSPARSE-best algorithm (warm): " + ", ".join(f"{k} {v}" for k, v in w.cus_alg.value_counts().items()), ""]
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
