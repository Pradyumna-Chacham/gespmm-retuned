"""Load benchmark CSVs (schema v1/v2) and matrix features into tidy DataFrames.

One row = one (experiment, backend, matrix, N, variant, threads, timing mode) measurement.
Re-runs of the same key keep the latest row. `valid` marks rows that may be plotted:
validated correct, status ok, and timed.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

from . import schema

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


# --- Parquet or CSV ------------------------------------------------------------------------------------------
# results/parquet/ (made by scripts/data/to_parquet.py or unpacked by scripts/fetch_results.sh) holds the same
# tables the CSV readers below build: <table>/exp=<folder>/part-0.parquet, tables gpu, cpu, ncu, torch, maxagg,
# traces. GESPMM_PARQUET=0 forces the CSV path; GESPMM_PARQUET_DIR picks another directory.
PARQUET_TABLES = ("gpu", "cpu", "ncu", "torch", "maxagg", "traces")


def parquet_dir(raw_root: str) -> str | None:
    """The Parquet directory next to raw_root (results/raw -> results/parquet), or None to read CSVs."""
    if os.environ.get("GESPMM_PARQUET", "1") == "0":
        return None
    d = os.environ.get("GESPMM_PARQUET_DIR") or os.path.join(os.path.dirname(os.path.abspath(raw_root)), "parquet")
    if not os.path.isdir(d):
        return None
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print(f"[load] {d} exists but pyarrow is not installed: reading the CSVs instead", file=sys.stderr)
        return None
    return d


def read_parquet_table(pq_dir: str, table: str) -> pd.DataFrame | None:
    """All partitions of one table, concatenated in partition-name order; None when the table is absent."""
    files = sorted(glob.glob(os.path.join(pq_dir, table, "exp=*", "*.parquet")),
                   key=lambda f: (os.path.basename(os.path.dirname(f))[4:], f))  # by experiment name, as a groupby sorts
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True, sort=False)


def read_bench_csvs(raw_root: str) -> pd.DataFrame:
    """Every benchmark CSV under raw_root, concatenated as written (no coercion, no filtering), with `source` (path
    relative to raw_root) and a filled-in `exp_id`. Profiler CSVs and PyTorch results are read elsewhere. Files
    that have a `backend` column but no `matrix` column (the O5g loss logs) are kept here and dropped by
    `load_bench` (rows without a matrix), exactly as before."""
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
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def _bench_raw(raw_root: str) -> pd.DataFrame:
    pq = parquet_dir(raw_root)
    if pq:
        parts = [t for t in (read_parquet_table(pq, "gpu"), read_parquet_table(pq, "cpu")) if t is not None]
        if parts:
            df = pd.concat(parts, ignore_index=True, sort=False)
            return df.sort_values("source", kind="stable").reset_index(drop=True)  # the CSV path's file order
    return read_bench_csvs(raw_root)


def load_bench(raw_root: str, exps: list[str] | None = None) -> pd.DataFrame:
    """All benchmark rows under raw_root (profiler CSVs excluded). Raises schema.SchemaError on malformed rows."""
    df = _bench_raw(raw_root)
    if df.empty:
        return pd.DataFrame(columns=KEY)
    if exps:
        df = df[df["exp_id"].astype(str).isin(exps)]
    schema.validate_bench(df[df["matrix"].notna()])  # before coercion: names the CSV that is malformed
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["exp"] = df["exp_id"].astype(str)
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


def read_aux_csvs(raw_root: str, pattern: str) -> pd.DataFrame:
    """Concatenate the CSVs named `pattern` (torch_*.csv, maxagg*.csv) in path order; `source` is the path relative to raw_root."""
    frames = []
    for p in sorted(glob.glob(os.path.join(raw_root, "**", pattern), recursive=True)):
        d = pd.read_csv(p)
        d["source"] = os.path.relpath(p, raw_root)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _aux(raw_root: str, table: str, pattern: str) -> pd.DataFrame:
    pq = parquet_dir(raw_root)
    d = read_parquet_table(pq, table) if pq else None
    if d is None:
        d = read_aux_csvs(raw_root, pattern)
    elif not d.empty:
        d = d.sort_values("source", kind="stable").reset_index(drop=True)
    return d


def load_maxagg(raw_root: str) -> pd.DataFrame:
    """Max-aggregation benchmark rows (torch_ext/bench_max.py, I-16)."""
    return _aux(raw_root, "maxagg", "maxagg*.csv").drop(columns="source", errors="ignore")


def load_torch(raw_root: str) -> pd.DataFrame:
    """GCN benchmark rows (torch_ext/bench_gcn.py)."""
    d = _aux(raw_root, "torch", "torch_*.csv")
    if d.empty:
        return pd.DataFrame()
    schema.validate_torch(d)
    d = d.drop(columns="source")
    return d[d["correct"] == 1] if "correct" in d else d


def load_ncu(raw_root: str) -> pd.DataFrame:
    """Nsight Compute counters per (exp, mode, matrix, variant, N); Parquet when present, else ana.ncu.load_ncu on the CSVs."""
    pq = parquet_dir(raw_root)
    d = read_parquet_table(pq, "ncu") if pq else None
    if d is None:
        from . import ncu
        d = ncu.load_ncu(raw_root)
    schema.validate_ncu(d, raw_root)
    return d


def load_traces(raw_root: str) -> pd.DataFrame:
    """Per-warp timeline summaries (ana.trace.load_all); `path` is rebuilt under raw_root when read from Parquet."""
    pq = parquet_dir(raw_root)
    d = read_parquet_table(pq, "traces") if pq else None
    if d is None:
        from . import trace
        return trace.load_all(raw_root)
    d["path"] = d["path"].map(lambda p: os.path.join(raw_root, p))
    return d.sort_values("path", kind="stable").reset_index(drop=True)
