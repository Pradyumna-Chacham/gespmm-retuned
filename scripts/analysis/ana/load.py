"""Load benchmark CSVs (schema v1/v2) and matrix features into tidy DataFrames.

One row = one (experiment, backend, matrix, N, variant, threads, timing mode) measurement.
Re-runs of the same key keep the latest row. `valid` marks rows that may be plotted:
validated correct, status ok, and timed.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

NUMERIC = [
    "cf", "rpb", "vec", "ldg", "swizzle", "chunk", "nb", "threads", "simd", "M", "K", "nnz", "mean_deg", "cov",
    "max_deg", "frac_lt32", "N", "time_ms_med", "time_ms_min", "gflops", "correct", "max_err", "preprocess_ms",
    "trials", "iters", "time_ms_mean", "time_ms_std", "time_ms_max", "time_ms_cv", "t_first_ms", "grid_x", "grid_y",
    "block_x", "block_y", "regs_per_thread", "smem_static_b", "blocks_per_sm", "occ_theoretical", "waves",
    "sm_clock_mhz_avg", "mem_clock_mhz", "temp_c_max", "power_w_avg", "energy_mj_per_launch", "throttle_reasons",
    "gbps_ideal", "frac_peak_bw", "gflops_per_w", "imbalance",
]
KEY = ["exp", "backend", "matrix", "N", "variant", "threads", "timing_mode"]

SNAP_GNN = {"cora", "citeseer", "pubmed"}


def family(name: str) -> str:
    if "@" in name:  # a relabeled copy for the locality study (X14): name@random|degree|rcm
        return "locality"
    if name in SNAP_GNN:
        return "gnn"
    for p, fam in (("grid_", "grid"), ("paper_er_", "paper_er"), ("rmat_", "rmat"), ("size_", "size")):
        if name.startswith(p):
            return fam
    return "snap"


def _legacy_variant(row) -> str:
    """Schema-v1 rows (E4) have no `variant` column: rebuild it from kernel + knobs."""
    k = row.get("kernel", "")
    cf = int(row["cf"]) if pd.notna(row.get("cf")) else 1
    if k == "legacy_naive":
        return "legacy0"
    if k == "legacy_crc":
        return {1: "legacy1", 2: "legacy2", 4: "legacy3", 8: "legacy4"}.get(cf, "legacy?")
    if k == "naive":
        return f"naive_cf{cf}_rpb{int(row['rpb'])}"
    if k == "crc":
        return f"crc_cf{cf}_rpb{int(row['rpb'])}_v1_ldg0_sw0"
    return k


def load_bench(raw_root: str, exps: list[str] | None = None) -> pd.DataFrame:
    """All benchmark rows under raw_root (profiler CSVs excluded)."""
    frames = []
    for path in sorted(glob.glob(os.path.join(raw_root, "**", "*.csv"), recursive=True)):
        base = os.path.basename(path)
        if base.startswith(("ncu_", "torch_", "maxagg")) or base.endswith(".bench.csv"):
            continue  # Nsight Compute outputs, profile-mode rows and PyTorch results (GCN, max aggregation) are read elsewhere
        try:
            df = pd.read_csv(path, low_memory=False)
        except (pd.errors.EmptyDataError, UnicodeDecodeError):
            continue
        if "backend" not in df.columns:
            continue
        rel = os.path.relpath(os.path.dirname(path), raw_root)
        df["source"] = os.path.relpath(path, raw_root)
        if "exp_id" not in df.columns or df["exp_id"].isna().all():
            df["exp_id"] = "e4" if rel == "." else rel
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=KEY)
    df = pd.concat(frames, ignore_index=True, sort=False)
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["exp"] = df["exp_id"].astype(str)
    if exps:
        df = df[df["exp"].isin(exps)]
    if "variant" not in df.columns:
        df["variant"] = np.nan
    miss = df["variant"].isna()
    if miss.any():
        df.loc[miss, "variant"] = df[miss].apply(_legacy_variant, axis=1)
    if "timing_mode" not in df.columns:
        df["timing_mode"] = np.nan
    default_mode = pd.Series(np.where(df["backend"] == "cpu", "wall", "warm"), index=df.index)
    df["timing_mode"] = df["timing_mode"].fillna(default_mode)
    if "threads" not in df.columns:
        df["threads"] = np.nan
    df["threads"] = df["threads"].fillna(0)
    df = df.sort_values("ts").drop_duplicates(subset=KEY, keep="last")
    df["valid"] = (df["correct"] == 1) & (df["status"] == "ok") & df["time_ms_med"].notna()
    df = df[df["matrix"].notna()]  # a CSV of another kind that slipped past the filters above has no matrix column
    df["family"] = df["matrix"].map(family)
    return df.reset_index(drop=True)


def load_features(path: str) -> pd.DataFrame:
    """datasets.csv, plus datasets_locality.csv (the X14 relabelings) next to it when present."""
    f = pd.read_csv(path)
    loc = os.path.join(os.path.dirname(path), "datasets_locality.csv")
    if os.path.exists(loc):
        extra = pd.read_csv(loc)
        f = pd.concat([f, extra[~extra["matrix"].isin(f["matrix"])]], ignore_index=True)
    f["family"] = f["matrix"].map(family)
    return f.set_index("matrix")


def main_rows(df: pd.DataFrame, sub: str | None = None) -> pd.DataFrame:
    """The rows every main table uses: the main GPU (plus CPU rows), original vertex numbering, fp32."""
    d = on_device(df, sub or MAIN_DEVICE)
    if "matrix" in d:
        d = d[~d["matrix"].astype(str).str.contains("@", regex=False)]
    return fp32_sum(d)


def fp32_sum(df: pd.DataFrame) -> pd.DataFrame:
    """Only fp32 sum-SpMM rows: drops half precision (X17, compared in F27 only) and max aggregation
    (--op max, another operation). Any comparison of timings across experiments needs this, or a
    "best" time can silently be an fp16 one."""
    if "variant" not in df:
        return df
    v = df["variant"].astype(str)
    return df[~v.str.contains("f16", regex=False) & ~v.str.contains("_max", regex=False)]


MAIN_DEVICE = "5060"  # every table and figure is about this GPU unless it says otherwise


def on_device(df: pd.DataFrame, sub: str = MAIN_DEVICE) -> pd.DataFrame:
    """GPU rows measured on the device whose name contains `sub`, plus every CPU row. The
    cross-generation run (X13) puts other GPUs in the same raw tree; pooling across devices would
    average a P4000 with a 5060 Ti."""
    if "device" not in df or df.empty:
        return df
    gpu = df["backend"] == "gpu"
    return df[~gpu | df["device"].astype(str).str.contains(sub, regex=False)]


def attach_features(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Add the v2 features (datasets.csv) that benchmark rows don't carry."""
    extra = [c for c in feats.columns if c not in df.columns]
    return df.join(feats[extra], on="matrix")


def load_maxagg(raw_root: str) -> pd.DataFrame:
    """Max-aggregation benchmark rows (torch_ext/bench_max.py, I-16)."""
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(raw_root, "**", "maxagg*.csv"), recursive=True)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_torch(raw_root: str) -> pd.DataFrame:
    """GCN benchmark rows (torch_ext/bench_gcn.py)."""
    frames = [pd.read_csv(p) for p in glob.glob(os.path.join(raw_root, "**", "torch_*.csv"), recursive=True)]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    return d[d["correct"] == 1] if "correct" in d else d
