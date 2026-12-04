#!/usr/bin/env python3
"""XB (D-221, test B): the CPU headline on other CPUs (explainer pages 10, 11: "other CPUs not tested", "MKL may be faster
on an Intel CPU").

Same metric as the CPU headline (make_numbers.py cpu_final_campaign): ours = the deployable default `merge` (D-212), the
vendor bar = per-cell min time of mkl and aocl (only the libraries present on that CPU), cells with status != ok dropped,
finished matrices only (<csv>.done), 16 threads, all 118 matrices x six N. Ratio = vendor time / our time (> 1: ours faster).
Wins / losses use the headline's 3 % band (> 1.03 win, < 1/1.03 loss). Reads one results/raw directory per CPU:
  CFX_skx   Intel Skylake (MKL's native path)         CFX_siena   AMD EPYC 8004 (Zen 4c)        CF1   Turin headline (EPYC 9115)
Pre-registered verdicts (D-221):
  B1  "MKL may be faster on an Intel CPU": supported if geomean(MKL time / our time) < 0.99 over all skylake cells
  B2  "the CPU result is not specific to Turin": supported if geomean(best vendor / ours) >= 1.00 on both skylake and siena

  python scripts/analysis/xb_analysis.py [skx_dir [siena_dir [turin_dir [out_dir]]]]
  defaults: results/raw/CFX_skx results/raw/CFX_siena results/raw/CF1 results/analysis_final/XB
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
A = sys.argv[1:]
DIRS = {"skylake": A[0] if len(A) > 0 else os.path.join(REPO, "results", "raw", "CFX_skx"),
        "siena": A[1] if len(A) > 1 else os.path.join(REPO, "results", "raw", "CFX_siena"),
        "turin": A[2] if len(A) > 2 else os.path.join(REPO, "results", "raw", "CF1")}
OUT = A[3] if len(A) > 3 else os.path.join(REPO, "results", "analysis_final", "XB")
OURS = "merge"
BAND = 1.03


def gm(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def load(d: str):
    """(per-cell ratio table, cpu model, matrices) of one results directory, or None."""
    fs = [f for f in glob.glob(os.path.join(d, "cpu_*.csv")) if os.path.exists(f + ".done")]
    if not fs:
        return None
    x = pd.concat(pd.read_csv(f, low_memory=False) for f in fs)
    model = str(x["device"].dropna().iloc[0]) if "device" in x.columns and x["device"].notna().any() else "?"
    x = x[(x.status == "ok") & (x.threads == 16)]
    t = x.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
    if OURS not in t.columns:
        return None
    vend = t[[c for c in ("mkl", "aocl") if c in t.columns]].min(axis=1)
    r = pd.DataFrame({"vs_best": vend / t[OURS], "vs_bf16": vend / t["merge+bf16"] if "merge+bf16" in t.columns else np.nan})
    for v in ("mkl", "aocl"):
        r[f"vs_{v}"] = t[v] / t[OURS] if v in t.columns else np.nan
    return r.dropna(how="all"), model, len(fs)


def wtl(r: pd.Series) -> str:
    r = r.dropna()
    return f"{int((r > BAND).sum())}/{int(((r <= BAND) & (r >= 1 / BAND)).sum())}/{int((r < 1 / BAND).sum())}"


def table(res: dict) -> list[str]:
    cols = [("vs_mkl", "ours / MKL"), ("vs_aocl", "ours / AOCL"), ("vs_best", "ours / best vendor"), ("vs_bf16", "bf16 / best vendor")]
    L = ["| CPU | matrices | cells | " + " | ".join(n for _, n in cols) + " | W/T/L vs best |", "|---|---|---|" + "---|" * (len(cols) + 1)]
    for k, (r, model, nm) in res.items():
        vals = [gm(r[c]) for c, _ in cols]
        L.append(f"| {k} ({model}) | {nm} | {int(r.vs_best.notna().sum())} | " + " | ".join("n/a" if v != v else f"{v:.3f}" for v in vals)
                 + f" | {wtl(r.vs_best)} |")
    return L


def main() -> None:
    res = {}
    for k, d in DIRS.items():
        out = load(d) if os.path.isdir(d) else None
        if out is None:
            print(f"{k}: no finished matrices with `{OURS}` in {d}")
            continue
        res[k] = out
    os.makedirs(OUT, exist_ok=True)
    L = ["# XB: the CPU headline on other CPUs (D-221, test B)", "",
         f"Ours = `{OURS}`; vendor bar = per-cell min of the vendor libraries present (skylake: MKL only; siena and turin: MKL and AOCL). "
         "Ratio = vendor time / our time, geomean over cells (> 1: ours faster). W/T/L with the headline's 3 % band.", "",
         "## Overall", ""] + table(res) + [""]
    rows = []
    for k, (r, _, _) in res.items():
        n = r.index.get_level_values("N")
        for nn in sorted(set(n)):
            s = r[n == nn]
            rows.append({"cpu": k, "N": nn, "cells": int(s.vs_best.notna().sum()), "vs_mkl": gm(s.vs_mkl), "vs_aocl": gm(s.vs_aocl),
                         "vs_best": gm(s.vs_best), "vs_bf16": gm(s.vs_bf16), "wtl_vs_best": wtl(s.vs_best)})
        r.to_csv(os.path.join(OUT, f"cells_{k}.csv"))
    pn = pd.DataFrame(rows)
    pn.to_csv(os.path.join(OUT, "per_N.csv"), index=False)
    L += ["## By N", ""]
    if len(pn):
        L += ["| CPU | N | cells | ours / MKL | ours / AOCL | ours / best vendor | W/T/L vs best |", "|---|---|---|---|---|---|---|"]
        f = lambda v: "n/a" if v != v else f"{v:.3f}"  # noqa: E731
        L += [f"| {r.cpu} | {r.N} | {r.cells} | {f(r.vs_mkl)} | {f(r.vs_aocl)} | {f(r.vs_best)} | {r.wtl_vs_best} |" for r in pn.itertuples()]
    L.append("")

    b1 = None
    if "skylake" in res:
        b1 = bool(gm(res["skylake"][0].vs_mkl) < 0.99)
    b2 = None
    if "skylake" in res and "siena" in res:
        b2 = bool(all(gm(res[k][0].vs_best) >= 1.00 for k in ("skylake", "siena")))
    elif any(k in res for k in ("skylake", "siena")):  # one CPU in: already refuted if it is below 1.00
        b2 = False if any(gm(res[k][0].vs_best) < 1.00 for k in ("skylake", "siena") if k in res) else None
    s = lambda v: "None" if v is None else str(v)  # noqa: E731
    L += ["## Verdicts (pre-registered, D-221)", "",
          f"- B1 (MKL may be faster on an Intel CPU; geomean MKL / ours < 0.99 on skylake): {s(b1)}",
          f"- B2 (CPU result not specific to Turin; ours / best vendor >= 1.00 on skylake and siena): {s(b2)}"]
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nB1: {s(b1)}\nB2: {s(b2)}")


if __name__ == "__main__":
    main()
