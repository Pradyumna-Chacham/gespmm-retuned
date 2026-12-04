#!/usr/bin/env python3
"""XE (D-221 test E): how much of the authors' 1.37-1.43x over cuSPARSE was csrmm2 (explainer page 7)?

Reads results/raw/XE_<gpu>/{csrmm2_<m>.csv, gpu_<m>.csv} (job scripts/slurm/xe_csrmm2.sbatch). Per GPU, per cell (matrix, N):
  csrmm2_best   fastest ok method among csrmm2_nn, csrmm2_nt           (cuSPARSE 11.7.5 legacy API, tools/csrmm2_bench.cpp)
  cus11_best    fastest ok method among spmm11_default / csr_alg1 / csr_alg2 / csr_alg3 (generic API of the same library)
  cus12_best    fastest ok of bench_gpu's cusparse_default / csr_alg1 / csr_alg2 / csr_alg3 (cuSPARSE 12.9, today's baseline)
  authors_best  fastest ok of the authors' five kernels (bench_gpu legacy0..legacy4, gpu/legacy_kernels.cuh):
                legacy0 spmm_test0 naive (one warp per row), legacy1 spmm_test1 CRC, legacy2 spmm_test2 CRC + CWM CF=2,
                legacy3 spmm_test3 CRC + CWM CF=4, legacy4 spmm_test4 CRC + CWM CF=8 (all at tile_row = 8)
Geomeans (overall and per N) of time ratios, > 1 = numerator slower: csrmm2/cus12, csrmm2/cus11, authors/csrmm2, authors/cus12.
Share of the authors' 1.40x explained by csrmm2 = log(csrmm2/cus12) / log(1.40) (overall geomean; > 1 means more than all of it).
Pre-registered E1: csrmm2 explains most of the authors' margin if csrmm2/cus12 >= 1.25 on all GPUs, part if 1.05-1.25, none if < 1.05.
Only cells where all four bests exist enter the geomeans (cells with a wrong / unsupported / missing method are counted and listed).

  python scripts/analysis/xe_analysis.py [results/raw] [results/analysis_final/XE]
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/analysis_final/XE"
CSRMM2 = ["csrmm2_nn", "csrmm2_nt"]
CUS11 = ["spmm11_default", "spmm11_csr_alg1", "spmm11_csr_alg2", "spmm11_csr_alg3"]
CUS12 = ["cusparse_default", "cusparse_csr_alg1", "cusparse_csr_alg2", "cusparse_csr_alg3"]
AUTHORS = ["legacy0", "legacy1", "legacy2", "legacy3", "legacy4"]
AUTHORS_MARGIN = 1.40  # midpoint of the paper's 1.37-1.43x


def gm(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def read_all(pattern: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(pattern)):
        try:
            d = pd.read_csv(f)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            print(f"warning: unreadable {f}")
            continue
        if len(d):
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def best(d: pd.DataFrame, methods: list[str], col: str, name: str) -> pd.Series:
    s = d[(d[col].isin(methods)) & (d["status"] == "ok")]
    return s.groupby(["matrix", "N"])["time_ms_med"].min().rename(name)


def per_gpu(gdir: str) -> tuple[pd.DataFrame | None, dict]:
    c = read_all(os.path.join(gdir, "csrmm2_*.csv"))
    g = read_all(os.path.join(gdir, "gpu_*.csv"))
    info = {"gpu": os.path.basename(gdir)[3:], "n_matrices_csrmm2": 0, "n_matrices_gpu": 0}
    if c.empty or g.empty:
        return None, info
    info["n_matrices_csrmm2"] = c["matrix"].nunique()
    info["n_matrices_gpu"] = g["matrix"].nunique()
    info["cusparse_version"] = ",".join(sorted(c["cusparse_version"].astype(str).unique()))
    info["device"] = ",".join(sorted(c["device"].astype(str).unique()))
    # status census of the csrmm2 CSVs (wrong would mean a layout or API misuse)
    info["csrmm2_status"] = c.groupby(["method", "status"]).size().unstack(fill_value=0)
    cells = pd.concat(
        [best(c, CSRMM2, "method", "csrmm2"), best(c, CUS11, "method", "cus11"),
         best(g, CUS12, "variant", "cus12"), best(g, AUTHORS, "variant", "authors")], axis=1)
    info["cells_total"] = len(cells)
    cells = cells.dropna().reset_index()
    info["cells_used"] = len(cells)
    cells["csrmm2_over_cus12"] = cells["csrmm2"] / cells["cus12"]
    cells["csrmm2_over_cus11"] = cells["csrmm2"] / cells["cus11"]
    cells["authors_over_csrmm2"] = cells["authors"] / cells["csrmm2"]
    cells["authors_over_cus12"] = cells["authors"] / cells["cus12"]
    # which of csrmm2's two layouts / the authors' kernels win how often
    pick = c[(c["status"] == "ok") & c["method"].isin(CSRMM2)].sort_values("time_ms_med").groupby(["matrix", "N"]).head(1)
    info["csrmm2_winner"] = pick["method"].value_counts().to_dict()
    pick = g[(g["status"] == "ok") & g["variant"].isin(AUTHORS)].sort_values("time_ms_med").groupby(["matrix", "N"]).head(1)
    info["authors_winner"] = pick["variant"].value_counts().to_dict()
    return cells, info


RATIOS = ["csrmm2_over_cus12", "csrmm2_over_cus11", "authors_over_csrmm2", "authors_over_cus12"]


def summarize(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, d in [("all", cells)] + [(int(k), v) for k, v in cells.groupby("N")]:
        r = {"N": n, "cells": len(d)}
        for k in RATIOS:
            r[k] = gm(d[k])
        r["share_of_1.40x"] = np.log(r["csrmm2_over_cus12"]) / np.log(AUTHORS_MARGIN) if r["csrmm2_over_cus12"] > 0 else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def verdict(vals: dict[str, float]) -> str:
    if not vals:
        return "E1: no data"
    lo, hi = min(vals.values()), max(vals.values())
    per = ", ".join(f"{k} {v:.3f}" for k, v in vals.items())
    if lo >= 1.25:
        word = "csrmm2 explains MOST of the authors' margin"
    elif hi < 1.05:
        word = "csrmm2 explains NONE of the authors' margin"
    elif lo >= 1.05 and hi < 1.25:
        word = "csrmm2 explains PART of the authors' margin"
    else:
        word = "csrmm2 explains PART of the authors' margin (mixed across GPUs)"
    return f"E1: {word} (csrmm2/cus12 geomean per GPU: {per}; {len(vals)} GPU(s))"


def main() -> int:
    gdirs = sorted(d for d in glob.glob(os.path.join(RAW, "XE_*")) if os.path.isdir(d))
    if not gdirs:
        print(f"no XE_* directories under {RAW}")
        return 1
    os.makedirs(OUT, exist_ok=True)
    md = ["# XE: csrmm2 vs cuSPARSE 12.9 vs the authors' kernels (D-221 test E)", "",
          "Time ratios, geomean over cells, > 1 = numerator slower. csrmm2 = best of csrmm2 nn / nt (cuSPARSE 11.7.5), "
          "cus11 = best generic SpMM of 11.7.5, cus12 = best of 4 algorithms of cuSPARSE 12.9, authors = best of their 5 kernels.", ""]
    overall: dict[str, float] = {}
    for gdir in gdirs:
        cells, info = per_gpu(gdir)
        gpu = info["gpu"]
        if cells is None or cells.empty:
            print(f"{gpu}: no usable data")
            md += [f"## {gpu}", "", "no usable data", ""]
            continue
        s = summarize(cells)
        s.to_csv(os.path.join(OUT, f"summary_{gpu}.csv"), index=False)
        cells.to_csv(os.path.join(OUT, f"cells_{gpu}.csv"), index=False)
        a = s[s["N"] == "all"].iloc[0]
        overall[gpu] = float(a["csrmm2_over_cus12"])
        print(f"\n== {gpu} ({info.get('device')}, cuSPARSE {info.get('cusparse_version')}): {info['cells_used']}/{info['cells_total']} cells, "
              f"{info['n_matrices_csrmm2']} csrmm2 / {info['n_matrices_gpu']} bench_gpu matrices")
        print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("csrmm2 status census:\n" + info["csrmm2_status"].to_string())
        print("csrmm2 layout winner:", info["csrmm2_winner"], "| authors kernel winner:", info["authors_winner"])
        md += [f"## {gpu} ({info.get('device')}, cuSPARSE {info.get('cusparse_version')})", "",
               f"{info['cells_used']} of {info['cells_total']} cells have all four bests "
               f"({info['n_matrices_csrmm2']} csrmm2 / {info['n_matrices_gpu']} bench_gpu matrices).", "",
               s.to_markdown(index=False, floatfmt=".3f"), "",
               "csrmm2 status census:", "", info["csrmm2_status"].to_markdown(), "",
               f"csrmm2 winner by cell: {info['csrmm2_winner']}; authors' winner by cell: {info['authors_winner']}", ""]
    v = verdict(overall)
    print("\n" + v)
    md += ["## Verdict", "", v, ""]
    shares = ", ".join(f"{k} {np.log(x) / np.log(AUTHORS_MARGIN):.2f}" for k, x in overall.items())
    print("share of the authors' 1.40x explained (log csrmm2/cus12 / log 1.40):", shares)
    md += [f"Share of the authors' 1.40x explained: {shares}", ""]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
