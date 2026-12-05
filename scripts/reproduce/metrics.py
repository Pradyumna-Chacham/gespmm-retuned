"""Shared metric definitions for the reproduction check (make_expected.py and compare.py).

Per (matrix, N) cell:
  GPU (warm timing only): auto_vs_cusparse, paper_vs_cusparse, authors_vs_cusparse
      cus_best = min time over the four cusparse_* variants.
  CPU (16 threads):       merge_vs_mkl, merge_vs_vendor_best
      vendor best = min(mkl, aocl if present).
Rows whose status is not "ok" or whose correct flag is not 1 are dropped first.
"""
import glob
import os

import numpy as np
import pandas as pd

GPU_METRICS = ["auto_vs_cusparse", "paper_vs_cusparse", "authors_vs_cusparse"]
CPU_METRICS = ["merge_vs_mkl", "merge_vs_vendor_best"]
PAPER_VARIANT = "crc_cf2_rpb8_v1_ldg0_sw0"
AUTHORS_VARIANT = "legacy2"
CUSPARSE = ["cusparse_default", "cusparse_csr_alg1", "cusparse_csr_alg2", "cusparse_csr_alg3"]
CPU_THREADS = 16


def read_matrices(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def read_csvs(directory, prefix, matrices):
    """Concatenate <prefix>_<matrix>.csv for the check matrices found in directory."""
    frames = []
    for m in matrices:
        for p in glob.glob(os.path.join(directory, f"{prefix}_{m}.csv")):
            frames.append(pd.read_csv(p, low_memory=False))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _clean(df):
    if df.empty:
        return df
    return df[(df["status"] == "ok") & (df["correct"] == 1)]


def _pivot(df):
    return df.groupby(["matrix", "N", "variant"])["time_ms_med"].min().unstack("variant")


def _long(ratio, side, metric):
    r = ratio.dropna().replace([np.inf, -np.inf], np.nan).dropna()
    out = r.reset_index()
    out.columns = ["matrix", "N", "value"]
    out.insert(0, "metric", metric)
    out.insert(0, "side", side)
    return out


def gpu_cells(df):
    df = _clean(df)
    if df.empty:
        return pd.DataFrame(columns=["side", "matrix", "N", "metric", "value"])
    df = df[df["timing_mode"] == "warm"]
    t = _pivot(df)
    have = [c for c in CUSPARSE if c in t.columns]
    cus = t[have].min(axis=1) if have else pd.Series(np.nan, index=t.index)
    parts = []
    for metric, var in (("auto_vs_cusparse", "auto"), ("paper_vs_cusparse", PAPER_VARIANT),
                        ("authors_vs_cusparse", AUTHORS_VARIANT)):
        if var in t.columns:
            parts.append(_long(cus / t[var], "gpu", metric))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["side", "matrix", "N", "metric", "value"])


def cpu_cells(df):
    df = _clean(df)
    if df.empty:
        return pd.DataFrame(columns=["side", "matrix", "N", "metric", "value"])
    df = df[df["threads"] == CPU_THREADS]
    t = _pivot(df)
    if "merge" not in t.columns or "mkl" not in t.columns:
        return pd.DataFrame(columns=["side", "matrix", "N", "metric", "value"])
    vendors = [c for c in ("mkl", "aocl") if c in t.columns]
    parts = [_long(t["mkl"] / t["merge"], "cpu", "merge_vs_mkl")]
    if "aocl" in vendors:
        parts.append(_long(t[vendors].min(axis=1) / t["merge"], "cpu", "merge_vs_vendor_best"))
    return pd.concat(parts, ignore_index=True)


def geomean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")
