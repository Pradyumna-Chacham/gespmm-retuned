"""G11 analysis (docs/review/GPU.md G11, G11_SPEC.md): ours (`auto`) against dgSPARSE and Sputnik, RTX 5060 Ti, warm.

  .venv/bin/python scripts/analysis/g11_analysis.py   -> results/analysis_g11/{SUMMARY.md, cells.csv}

Three processes per matrix, each with its own cuSPARSE and `auto`, so every ratio below is same-run:
  G11     cusparse (4 algs), dgSPARSE's 4 row-balanced algorithms (default, seq_row, par_row, rc_row), Sputnik, auto
  G11nnz  cusparse, dgSPARSE's 3 nnz-balanced algorithms (seq_nnz, par_nnz, rc_nnz; C zeroed inside the timed call), auto
  G11fix  N = 512 again without Sputnik for the 3 matrices where Sputnik crashed the G11 process (cit-Patents,
          sx-stackoverflow, wiki-Talk); it replaces G11's (incomplete) N = 512 cells for them.
One (matrix, N) is a cell. Ratios are baseline time ÷ auto (> 1: ours faster).
  vs_dg   min over processes of (best dgSPARSE alg in that process ÷ auto in that process): best of all 7 algorithms
  vs_sp   Sputnik ÷ auto (G11); Sputnik's row swizzle (preprocess_ms) is not in its time and is reported separately
  vs_cus  best cuSPARSE ÷ auto (G11)
  vs_ext  min(vs_cus, vs_dg, vs_sp): auto against the fastest GPU baseline for that cell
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
OUT = os.path.join(REPO, "results", "analysis_g11")
SYNTH = ["grid", "rmat", "paper_er", "size"]
EXPS = ["G11", "G11nnz", "G11fix"]


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def read(exp: str) -> pd.DataFrame:
    fs = [f for f in sorted(glob.glob(os.path.join(RAW, exp, "gpu_*.csv"))) if os.path.getsize(f) > 0]
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    d["proc"] = exp
    return d


def group(v: str) -> str:
    if v.startswith("cusparse"):
        return "cus"
    if v.startswith("dgsparse"):
        return "dg"
    return {"sputnik": "sp", "auto": "auto"}.get(v, "other")


def wtl_of(ratio, cv_a, cv_b) -> str:
    if not np.isfinite(ratio):
        return ""
    t = stats.tie_threshold(cv_a, cv_b)
    return "W" if ratio > 1 + t else ("L" if ratio < 1 / (1 + t) else "T")


def main() -> None:
    d = pd.concat([read(e) for e in EXPS], ignore_index=True)
    d = d[d.timing_mode == "warm"].copy()
    for c in ("time_ms_med", "time_ms_cv", "preprocess_ms", "N"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["N"] = d.N.astype(int)
    fixed = set(d[d.proc == "G11fix"].matrix)
    # G11fix replaces G11's N = 512 cells for the matrices it covers
    d = d[~((d.proc == "G11") & d.matrix.isin(fixed) & (d.N == 512))]
    d.loc[d.proc == "G11fix", "proc"] = "G11"
    d["grp"] = d.variant.map(group)

    # status per variant over the expected cells (a crash leaves no row: counted as `crashed`)
    mats = sorted(set(d.matrix))
    Ns = sorted(set(d.N))
    vstat = []
    for (proc, v), g in d.groupby(["proc", "variant"]):
        ok = ((g.status == "ok") & (g.correct == 1)).sum()
        wrong = (g.status == "wrong").sum()
        other = len(g) - ok - wrong
        exp_cells = len(mats) * len(Ns)
        vstat.append(dict(proc=proc, variant=v, ok=ok, wrong=wrong, other=other, crashed=exp_cells - len(g)))
    vstat = pd.DataFrame(vstat)

    ok = d[(d.status == "ok") & (d.correct == 1)]
    best = ok.sort_values("time_ms_med").groupby(["proc", "matrix", "N", "grp"]).head(1)
    p = best.set_index(["proc", "matrix", "N", "grp"])[["time_ms_med", "time_ms_cv", "variant", "preprocess_ms"]]

    cells = []
    for m in mats:
        for n in Ns:
            r = dict(matrix=m, N=n)
            def get(proc, grp, col="time_ms_med"):
                k = (proc, m, n, grp)
                return p.loc[k, col] if k in p.index else np.nan
            a1, a2 = get("G11", "auto"), get("G11nnz", "auto")
            if not np.isfinite(a1):
                continue
            r["auto"] = a1
            r["auto_cv"] = get("G11", "auto", "time_ms_cv")
            r["cus"], r["cus_alg"] = get("G11", "cus"), get("G11", "cus", "variant")
            r["vs_cus"] = r["cus"] / a1
            r["wtl_cus"] = wtl_of(r["vs_cus"], get("G11", "cus", "time_ms_cv"), r["auto_cv"])
            # dgSPARSE: best of the row-balanced (G11) and nnz-balanced (G11nnz) algorithms, each against its own auto
            opts = []
            for proc, a in (("G11", a1), ("G11nnz", a2)):
                t = get(proc, "dg")
                if np.isfinite(t) and np.isfinite(a):
                    opts.append((t / a, get(proc, "dg", "variant"), get(proc, "dg", "time_ms_cv"),
                                 get(proc, "auto", "time_ms_cv")))
            if opts:
                vs, alg, cv_d, cv_a = max(opts, key=lambda o: -o[0])  # the smallest ratio = dgSPARSE's best
                r.update(vs_dg=vs, dg_alg=alg, wtl_dg=wtl_of(vs, cv_d, cv_a))
            sp = get("G11", "sp")
            if np.isfinite(sp):
                r.update(sp=sp, vs_sp=sp / a1, sp_pre_ms=get("G11", "sp", "preprocess_ms"),
                         wtl_sp=wtl_of(sp / a1, get("G11", "sp", "time_ms_cv"), r["auto_cv"]))
            # Sputnik status in this cell (ok / wrong / crashed)
            g = d[(d.proc == "G11") & (d.matrix == m) & (d.N == n) & (d.variant == "sputnik")]
            r["sp_status"] = g.status.iloc[0] if len(g) else "crashed"
            # the fastest baseline for this cell, and auto's W/T/L against it (that baseline's own tie band)
            opts = [(r[k], name, r[w]) for k, name, w in (("vs_cus", "cuSPARSE", "wtl_cus"), ("vs_dg", "dgSPARSE", "wtl_dg"),
                                                          ("vs_sp", "Sputnik", "wtl_sp")) if np.isfinite(r.get(k, np.nan))]
            if opts:
                r["vs_ext"], r["best_ext"], r["wtl_ext"] = min(opts)
            cells.append(r)
    c = pd.DataFrame(cells)
    c["family"] = c.matrix.map(load.family)
    c["real"] = ~c.family.isin(SYNTH)
    os.makedirs(OUT, exist_ok=True)
    c.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    def wtl(s):
        v = s.value_counts()
        return f"{v.get('W', 0)}/{v.get('T', 0)}/{v.get('L', 0)}"

    def row(label, g):
        return (f"| {label} | {len(g)} | {gmean(g.vs_cus):.3f} | {gmean(g.vs_dg):.3f} | {wtl(g.wtl_dg)} | "
                f"{g.vs_dg.notna().sum()} | {gmean(g.vs_sp):.3f} | {wtl(g.wtl_sp)} | {g.vs_sp.notna().sum()} | "
                f"{gmean(g.vs_ext):.3f} | {wtl(g.wtl_ext)} |")

    hdr = ("| group | cells | vs cuSPARSE | vs dgSPARSE (best of 7) | dg W/T/L | dg cells | vs Sputnik | sp W/T/L | "
           "sp cells | vs best GPU baseline | best W/T/L |")
    sep = "|" + "---|" * (hdr.count("|") - 1)
    real = c[c.real]
    sp_ok = c[c.vs_sp.notna()]
    L = ["# G11: ours (auto) against dgSPARSE and Sputnik (RTX 5060 Ti, warm, same run)", "",
         f"{c.matrix.nunique()} matrices, {len(c)} cells (N = {', '.join(map(str, Ns))}). Ratios are baseline ÷ auto "
         "(> 1: ours faster), geomean; W = ours faster beyond the same-run tie band.", "",
         "## Overall", "", hdr, sep, row("all", c), row("real graphs", real), "",
         "## By N", "", hdr, sep] + [row(f"N={n}", g) for n, g in c.groupby("N")] + [
         "", "## By family", "", hdr, sep] + [row(f, g) for f, g in c.groupby("family")] + [
         "", "## Fastest GPU baseline per cell", "",
         ", ".join(f"{k} {v}" for k, v in c.best_ext.value_counts().items()), "",
         "## dgSPARSE's winning algorithm", "",
         ", ".join(f"{k} {v}" for k, v in c.dg_alg.value_counts().items()), "",
         "## Sputnik row swizzle (preprocess) ÷ one Sputnik SpMM", "",
         f"geomean {gmean(sp_ok.sp_pre_ms / sp_ok.sp):.2f}, median {(sp_ok.sp_pre_ms / sp_ok.sp).median():.2f} "
         f"(host sort + upload, once per matrix; not in the ratios above)", "",
         "## Variant status (expected cells per variant: matrices × N; a crash leaves no row)", "",
         vstat.to_markdown(index=False), "",
         "## Sputnik cells that are not ok", "",
         c[c.sp_status != "ok"][["matrix", "N", "sp_status"]].assign(
             KN=lambda t: t.matrix.map(d.drop_duplicates("matrix").set_index("matrix").K) * t.N)
         .to_markdown(index=False) if (c.sp_status != "ok").any() else "none", "",
         "## Cells where auto loses to the best GPU baseline beyond the tie band", "",
         c[(c.wtl_cus == "L") | (c.wtl_dg == "L") | (c.wtl_sp == "L")]
         .sort_values("vs_ext")[["matrix", "family", "N", "vs_cus", "vs_dg", "dg_alg", "vs_sp", "best_ext"]]
         .head(40).to_markdown(index=False, floatfmt=".3f")]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
