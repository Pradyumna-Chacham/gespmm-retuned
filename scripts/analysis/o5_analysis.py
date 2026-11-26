"""O5 analysis (docs/review/O5_SPEC.md, GPU.md O5): fp16 / bf16 features (B and C in 2 bytes, fp32 accumulation) in the
row-split and merge-path kernels, RTX 5060 Ti, warm.

  .venv/bin/python scripts/analysis/o5_analysis.py   -> results/analysis_o5/{SUMMARY.md, cells.csv}

Reads results/raw/O5h (--precision f16) and results/raw/O5b (--precision bf16), one process per matrix, plus the fp32
`auto` rows of the O2 full run (results/raw/O2). One (matrix, N) is a cell; only status == ok & correct == 1 rows count.
  Same run:  auto_T vs the best cusparse_T_* (T = f16 / bf16) of the same file; ratio = cuSPARSE / auto_T (> 1: auto faster);
             W / T / L with stats.tie_threshold (same-run floor 1 %).
  Cross run: auto_T vs fp32 `auto` from O2; ratio = fp32 auto / auto_T (> 1: 2-byte faster); tie floor 2 % (R0).
  Tables: overall, real graphs (families gnn + snap), by N, by family; how often auto_T took the merge path (`kernel` column).
  Acceptance: 2-byte auto >= 1.3x fp32 auto at N >= 128 (geomean), per type.
If results/raw/O5g exists: per (graph, hidden, precision) final loss and the max per-epoch relative loss difference against
fp32, the acceptance line "within 1 % after 200 epochs", and the per-epoch time against fp32.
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
OUT = os.path.join(REPO, "results", "analysis_o5")
TYPES = (("f16", "O5h"), ("bf16", "O5b"))
RULES = ["auto", "auto_vx2"]
REAL = ("gnn", "snap")
TARGET = 1.3


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def wtl_of(ratio, cv_a, cv_b, cross_run=False) -> str:
    """ratio > 1: the numerator's rival is slower, i.e. the variant under test wins."""
    if not np.isfinite(ratio):
        return ""
    t = stats.tie_threshold(cv_a, cv_b, cross_run=cross_run)
    return "W" if ratio > 1 + t else ("L" if ratio < 1 / (1 + t) else "T")


def wtl(s) -> str:
    v = s.value_counts()
    return f"{v.get('W', 0)}/{v.get('T', 0)}/{v.get('L', 0)}"


def read_dir(d: str) -> pd.DataFrame:
    fs = [f for f in sorted(glob.glob(os.path.join(d, "gpu_*.csv"))) if os.path.getsize(f) > 0]
    if not fs:
        return pd.DataFrame()
    x = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    x = x[x.timing_mode == "warm"].copy()
    for c in ("time_ms_med", "time_ms_cv", "N"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["N"] = x.N.astype(int)
    return x[(x.status == "ok") & (x.correct == 1)]


def best_of(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Per (matrix, N): the fastest ok variant whose label starts with `prefix` (time and its CV)."""
    s = df[df.variant.astype(str).str.startswith(prefix)]
    if s.empty:
        return pd.DataFrame(columns=["time_ms_med", "time_ms_cv"])
    i = s.groupby(["matrix", "N"]).time_ms_med.idxmin()
    return s.loc[i].set_index(["matrix", "N"])[["time_ms_med", "time_ms_cv"]]


def cells_for(tname: str, df: pd.DataFrame, base: pd.DataFrame, rule: str = "auto") -> pd.DataFrame:
    a = df[df.variant == f"{rule}_{tname}"].groupby(["matrix", "N"]).agg(
        auto=("time_ms_med", "min"), auto_cv=("time_ms_cv", "min"), kernel=("kernel", "first")).reset_index()
    cus = best_of(df, f"cusparse_{tname}").rename(columns={"time_ms_med": "cus", "time_ms_cv": "cus_cv"})
    a = a.join(cus, on=["matrix", "N"]).join(base, on=["matrix", "N"])
    a["type"] = tname
    a["rule"] = rule  # auto: fp32 auto's config as is; auto_vx2: VEC doubled (O5, bench header)
    a["family"] = a.matrix.map(load.family)
    a["merge"] = a.kernel.astype(str).eq("merge")
    a["gain_cus"] = a.cus / a.auto
    a["wtl_cus"] = [wtl_of(r, c1, c2) for r, c1, c2 in zip(a.gain_cus, a.cus_cv, a.auto_cv)]
    a["gain_f32"] = a.f32 / a.auto
    a["wtl_f32"] = [wtl_of(r, c1, c2, cross_run=True) for r, c1, c2 in zip(a.gain_f32, a.f32_cv, a.auto_cv)]
    return a


def table(c: pd.DataFrame, groups, gcol: str, wcol: str, extra_merge=True) -> list[str]:
    hdr = "| group | cells | geomean | W/T/L |" + (" merge path |" if extra_merge else "")
    L = [hdr, "|---|---|---|---|" + ("---|" if extra_merge else "")]
    for label, g in groups:
        x = g[gcol]
        row = f"| {label} | {x.notna().sum()} | {gmean(x):.3f} | {wtl(g[wcol])} |"
        if extra_merge:
            row += f" {int(g['merge'].sum())} ({100 * g['merge'].mean():.0f} %) |" if len(g) else " |"
        L.append(row)
    return L


def groups_of(c: pd.DataFrame):
    real = c[c.family.isin(REAL)]
    yield from [("all", c), ("real graphs", real)]
    yield from [(f"N >= 128", c[c.N >= 128])]


def sections(c: pd.DataFrame, tname: str, gcol: str, wcol: str, what: str) -> list[str]:
    L = [f"### {what}, overall", ""]
    L += table(c, list(groups_of(c)), gcol, wcol) + ["", f"### {what}, by N", ""]
    L += table(c, [(f"N={n}", g) for n, g in c.groupby("N")], gcol, wcol) + ["", f"### {what}, by family", ""]
    L += table(c, [(f, g) for f, g in c.groupby("family")], gcol, wcol) + [""]
    return L


def gcn_section() -> list[str]:
    d = os.path.join(RAW, "O5g")
    if not os.path.isdir(d):
        return []
    L = ["## GCN training (results/raw/O5g, ours_auto, autocast mixed precision, fp32 weights / loss / optimizer)", ""]
    curves, rows = {}, {}
    for prec in ("f32", "f16", "bf16"):
        p = os.path.join(d, f"loss_{prec}.csv")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            x = pd.read_csv(p)
            if "seed" not in x.columns:  # old single-seed files
                x["seed"] = 0
            curves[prec] = x
        q = os.path.join(d, f"gcn_{prec}.csv")
        if os.path.exists(q) and os.path.getsize(q) > 0:
            x = pd.read_csv(q)
            rows[prec] = x[(x.backend == "ours_auto") & (x.correct == 1)]
    if "f32" not in curves:
        return L + ["no fp32 loss curves (loss_f32.csv)", ""]

    def last(x, backend):  # (graph, hidden, seed) -> loss at the last epoch of that run
        x = x[x.backend == backend].sort_values("epoch")
        return x.groupby(["graph", "hidden", "seed"]).loss.last()

    ours32, torch32 = last(curves["f32"], "ours_auto"), last(curves["f32"], "torch_sparse")
    L += ["Loss-curve drift at the last epoch, per (graph, hidden), max over seeds: drift_lp = |ours_lp - ours_f32| / ours_f32; "
          "drift_f32 = |torch_f32 - ours_f32| / ours_f32 (the spread of two fp32 implementations from the same weights). "
          "Accept if drift_lp <= max(drift_f32, 1e-3).", ""]
    out = ["| graph | hidden | precision | seeds | drift_lp | drift_f32 | threshold | accept |", "|---|---|---|---|---|---|---|---|"]
    ok_all, n_rows = True, 0
    for prec in ("f16", "bf16"):
        if prec not in curves:
            continue
        lp = last(curves[prec], "ours_auto")
        for (g, h), _ in lp.groupby(level=["graph", "hidden"]):
            seeds = sorted(s for (gg, hh, s) in lp.index if gg == g and hh == h and (g, h, s) in ours32.index)
            if not seeds:
                continue
            d_lp = max(abs(lp[(g, h, s)] - ours32[(g, h, s)]) / abs(ours32[(g, h, s)]) for s in seeds)
            d_32 = [abs(torch32[(g, h, s)] - ours32[(g, h, s)]) / abs(ours32[(g, h, s)]) for s in seeds if (g, h, s) in torch32.index]
            d_32 = max(d_32) if d_32 else float("nan")
            thr = max(d_32, 1e-3) if d_32 == d_32 else 1e-3
            ok = d_lp <= thr
            ok_all &= bool(ok)
            n_rows += 1
            out.append(f"| {g} | {h} | {prec} | {len(seeds)} | {d_lp:.3g} | {d_32:.3g} | {thr:.3g} | {'yes' if ok else 'no'} |")
    if n_rows:
        L += out + ["", f"Acceptance (low-precision drift within the fp32-vs-fp32 spread, floor 1e-3): {'yes' if ok_all else 'NO'}", ""]
    else:
        L += ["no low-precision loss curves", ""]
    if "f32" in rows:
        b = rows["f32"].set_index(["graph", "hidden"])
        t = ["| graph | hidden | precision | epoch ms | fp32 epoch ms | epoch speedup | aggregation speedup | gate loss err | gate grad err |",
             "|---|---|---|---|---|---|---|---|---|"]
        for prec in ("f16", "bf16"):
            if prec not in rows:
                continue
            for _, r in rows[prec].iterrows():
                k = (r.graph, r.hidden)
                if k not in b.index:
                    continue
                f = b.loc[k]
                t.append(f"| {r.graph} | {r.hidden} | {prec} | {r.epoch_ms_med:.3f} | {f.epoch_ms_med:.3f} | "
                         f"{f.epoch_ms_med / r.epoch_ms_med:.3f} | {f.agg_ms_med / r.agg_ms_med:.3f} | "
                         f"{r.gate_loss_err:.3g} | {r.gate_grad_err:.3g} |")
        L += ["### Per-epoch time against fp32", ""] + t + [""]
    return L


def main() -> None:
    f32 = read_dir(os.path.join(RAW, "O2"))
    base = pd.DataFrame(columns=["f32", "f32_cv"])
    if not f32.empty:
        a32 = f32[f32.variant == "auto"].groupby(["matrix", "N"]).agg(f32=("time_ms_med", "min"), f32_cv=("time_ms_cv", "min"))
        base = a32
    else:
        print(f"no fp32 O2 rows in {os.path.join(RAW, 'O2')}: the cross-run comparison is empty")
    cs = []
    for tname, exp in TYPES:
        df = read_dir(os.path.join(RAW, exp))
        if df.empty:
            print(f"no CSVs in {os.path.join(RAW, exp)}")
            continue
        for rule in RULES:
            x = cells_for(tname, df, base, rule)
            if len(x):
                cs.append(x)
    gcn = gcn_section()
    if not cs and not gcn:
        return
    os.makedirs(OUT, exist_ok=True)
    L = ["# O5: fp16 / bf16 features in the row-split and merge-path kernels (RTX 5060 Ti, warm)", ""]
    if cs:
        c = pd.concat(cs, ignore_index=True)
        c.to_csv(os.path.join(OUT, "cells.csv"), index=False)
        L += ["Same-run ratio = best cuSPARSE of the same type / auto_T (> 1: auto faster); cross-run ratio = fp32 `auto` (O2) / auto_T "
              "(> 1: the 2-byte run is faster), tie floor 2 % (R0). W / T / L: auto_T better / tie / worse. "
              "`merge path` = cells where auto_T ran the merge kernel (`kernel` column).", ""]
        for tname, _ in TYPES:
            for rule in RULES:
                g = c[(c.type == tname) & (c.rule == rule)]
                if g.empty:
                    continue
                L += [f"## {rule}_{tname}: {g.matrix.nunique()} matrices, {len(g)} cells", ""]
                L += sections(g, tname, "gain_cus", "wtl_cus", f"{rule}_{tname} vs best cusparse_{tname} (same run)")
                L += sections(g, tname, "gain_f32", "wtl_f32", f"{rule}_{tname} vs fp32 auto (cross run)")
            # same-run head-to-head of the two lowp rules: auto_T time / auto_vx2_T time (> 1: vx2 faster)
            a = c[(c.type == tname) & (c.rule == "auto")].set_index(["matrix", "N"])
            v = c[(c.type == tname) & (c.rule == "auto_vx2")].set_index(["matrix", "N"])
            if len(a) and len(v):
                r = (a.auto / v.auto).dropna()
                L += [f"### auto_{tname} time / auto_vx2_{tname} time (same run, > 1: VEC doubling faster)", "",
                      f"all {gmean(r):.3f} over {len(r)} cells; N >= 128 {gmean(r[r.index.get_level_values('N') >= 128]):.3f}; "
                      f"cells faster by > 2 %: {(r > 1.02).sum()}, slower by > 2 %: {(r < 1 / 1.02).sum()}", ""]
        L += [f"## Acceptance (GPU.md O5: 2-byte `auto` >= {TARGET}x fp32 `auto` at N >= 128, geomean)", ""]
        for tname, _ in TYPES:
            for rule in RULES:
                g = c[(c.type == tname) & (c.rule == rule) & (c.N >= 128)]
                if g.empty:
                    continue
                x = gmean(g.gain_f32)
                L += [f"- {rule}_{tname}: geomean {x:.3f} over {g.gain_f32.notna().sum()} cells (>= {TARGET}? {'yes' if x >= TARGET else 'no'})"]
        L += [""]
    L += gcn
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
