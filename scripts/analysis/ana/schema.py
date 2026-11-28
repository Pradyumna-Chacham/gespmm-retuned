"""Hand-written schema checks for the benchmark tables (gpu, cpu, ncu, torch).

pandera is not installed in the project venv, so these are plain pandas checks. Every failure raises
`SchemaError` with a message that names the CSV file (or, for Nsight Compute, the experiment and matrix)
and the first offending rows; nothing is dropped or repaired here.

What is checked (raw tables, before ana/load.py coerces and de-duplicates):
  * required columns exist (the schema-v2 provenance columns are required except for the exempt files);
  * every numeric column parses as a number wherever it is non-empty;
  * `backend` in {gpu, cpu}, `status` in ALLOWED_STATUS, matrix / kernel / device are non-empty;
  * status ok  =>  correct == 1 and a positive time (time is empty only for the `trace` timing mode,
    which records per-warp timelines, not timings); status != ok  =>  correct != 1;
  * N, M, K positive, nnz >= 0, time >= 0;
  * CPU rows carry threads >= 1;
  * the key (matrix, N, variant, threads, run_id, exp_id, timing_mode) is unique. `timing_mode` is part of
    the key because one run writes warm, cold and graph rows for the same variant; load.py's own KEY
    (which has no run_id) is what de-duplicates re-runs afterwards.

Exemptions (EXEMPT_FILES, by path relative to results/raw):
  * e4_sanity.csv: the schema-v1 sanity run from experiment E4. It has no run_id / exp_id / git_commit /
    variant / timing_mode columns, so the provenance columns are not required and its 210 rows repeat
    the key (the same measurement is listed once per repeat).
Files that have a `backend` column but no `matrix` column (the O5g loss / GCN logs) are another kind of
table, not benchmark rows; `is_bench_frame` is how load.py tells them apart, and they are read by no loader.
"""
from __future__ import annotations

import pandas as pd

ALLOWED_STATUS = {"ok", "oom", "unsupported", "failed", "skipped_overflow", "wrong"}
ALLOWED_BACKEND = {"gpu", "cpu"}

REQUIRED = ["ts", "host", "device", "backend", "kernel", "matrix", "M", "K", "nnz", "N", "time_ms_med", "correct",
            "status"]
REQUIRED_V2 = ["run_id", "exp_id", "git_commit", "variant", "timing_mode"]
NONEMPTY = ["backend", "matrix", "kernel", "device", "status"]
BENCH_KEY = ["matrix", "N", "variant", "threads", "run_id", "exp_id", "timing_mode"]

EXEMPT_FILES = {
    "e4_sanity.csv": "schema v1 (no run_id / exp_id / git_commit / variant / timing_mode); repeated measurements share a key",
}

NCU_REQUIRED = ["exp", "mode", "matrix", "variant", "N", "gpu__time_duration.sum", "dram_bytes", "time_ms", "kernels"]
NCU_KEY = ["exp", "mode", "matrix", "variant", "N"]
TORCH_REQUIRED = ["exp_id", "graph", "backend", "correct", "epoch_ms_med", "status"]


class SchemaError(ValueError):
    pass


def is_bench_frame(df: pd.DataFrame) -> bool:
    return "backend" in df.columns and "matrix" in df.columns


def _fail(table: str, problem: str, bad: pd.DataFrame, cols: list[str] | None = None, src: str = "source") -> None:
    """Raise with the files and a few example rows."""
    files = sorted(bad[src].astype(str).unique()) if src in bad.columns else []
    shown = ", ".join(files[:5]) + (f", ... ({len(files)} files)" if len(files) > 5 else "")
    ex = ""
    if cols:
        ex = "\n  e.g. " + bad[list(dict.fromkeys(c for c in cols if c in bad.columns))].head(3).to_dict("records").__repr__()
    raise SchemaError(f"{table} schema: {problem} in {shown or 'unknown file'} ({len(bad)} rows){ex}")


def validate_bench(df: pd.DataFrame, table: str = "bench") -> None:
    """Check a concatenated benchmark frame that carries a `source` column (path of the CSV, relative to raw/)."""
    if df.empty:
        return
    if "source" not in df.columns:
        raise SchemaError(f"{table} schema: the frame has no `source` column")
    exempt = df["source"].isin(EXEMPT_FILES)
    absent = [c for c in REQUIRED + REQUIRED_V2 if c not in df.columns]
    if absent:
        raise SchemaError(f"{table} schema: no file has required column(s) {absent}")
    for src, g in df.groupby("source", sort=False):
        need = REQUIRED + ([] if src in EXEMPT_FILES else REQUIRED_V2)
        # time_ms_med is legitimately empty in files that only hold per-warp traces or skipped rows
        miss = [c for c in need if c != "time_ms_med" and g[c].isna().all()]
        if miss:
            raise SchemaError(f"{table} schema: {src} lacks (or has only empty) required column(s) {miss}")
    # typed columns: everything non-empty in a numeric column must parse
    from .load import NUMERIC  # local import: load.py imports this module
    for c in NUMERIC:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
            if bad.any():
                _fail(table, f"column `{c}` has non-numeric values", df[bad], ["matrix", "N", "variant", c])
    for c in NONEMPTY:
        bad = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if bad.any():
            _fail(table, f"empty `{c}`", df[bad], ["matrix", "N", "variant", "status"])
    bad = ~df["backend"].isin(ALLOWED_BACKEND)
    if bad.any():
        _fail(table, f"backend not in {sorted(ALLOWED_BACKEND)}", df[bad], ["backend", "matrix"])
    bad = ~df["status"].isin(ALLOWED_STATUS)
    if bad.any():
        _fail(table, f"status not in {sorted(ALLOWED_STATUS)}", df[bad], ["status", "matrix", "variant"])
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in ("N", "M", "K", "nnz", "time_ms_med", "correct", "threads")
           if c in df.columns}
    ok = df["status"] == "ok"
    trace = df["timing_mode"].astype(str).eq("trace") if "timing_mode" in df.columns else pd.Series(False, index=df.index)
    for name, bad in {
        "status ok but correct != 1": ok & (num["correct"] != 1),
        "status not ok but correct == 1": ~ok & (num["correct"] == 1),
        "status ok but no time": ok & ~trace & num["time_ms_med"].isna(),
        "negative time": num["time_ms_med"] < 0,
        "N <= 0 or missing": ~(num["N"] > 0),
        "M or K <= 0 or missing": ~((num["M"] > 0) & (num["K"] > 0)),
        "nnz < 0 or missing": ~(num["nnz"] >= 0),
        "cpu row without threads >= 1": (df["backend"] == "cpu") & ~(num["threads"] >= 1),
    }.items():
        if bad.any():
            _fail(table, name, df[bad], ["matrix", "N", "variant", "status", "correct", "time_ms_med", "threads"])
    keys = [c for c in BENCH_KEY if c in df.columns]
    d = df[~exempt].copy()
    d["threads"] = pd.to_numeric(d["threads"], errors="coerce").fillna(0) if "threads" in d else 0
    dup = d.duplicated(keys, keep=False)
    if dup.any():
        _fail(table, f"duplicate key {keys}", d[dup], keys)


def validate_ncu(df: pd.DataFrame, raw_root: str = "results/raw") -> None:
    """Check the per-(exp, mode, matrix, variant, N) table that ana/ncu.py builds."""
    if df.empty:
        return
    miss = [c for c in NCU_REQUIRED if c not in df.columns]
    if miss:
        raise SchemaError(f"ncu schema: missing column(s) {miss}")

    def where(g: pd.DataFrame) -> str:
        return ", ".join(sorted({f"{raw_root}/{r.exp}/ncu_{r.mode}_{r.matrix}.csv" for r in g.itertuples()})[:5])

    for c in ["N", "gpu__time_duration.sum", "dram_bytes", "time_ms", "kernels"]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise SchemaError(f"ncu schema: column `{c}` is not numeric (dtype {df[c].dtype})")
    for name, bad in {
        "N <= 0": ~(df["N"] > 0),
        "kernel time not positive": ~(df["gpu__time_duration.sum"] > 0),
        "no kernels": ~(df["kernels"] >= 1),
        "negative dram bytes": df["dram_bytes"] < 0,
        "empty exp / mode / matrix / variant": df[["exp", "mode", "matrix", "variant"]].isna().any(axis=1),
    }.items():
        if bad.any():
            raise SchemaError(f"ncu schema: {name} in {where(df[bad])} ({int(bad.sum())} rows)")
    dup = df.duplicated(NCU_KEY, keep=False)
    if dup.any():
        raise SchemaError(f"ncu schema: duplicate key {NCU_KEY} in {where(df[dup])}")


def validate_torch(df: pd.DataFrame, table: str = "torch") -> None:
    if df.empty:
        return
    miss = [c for c in TORCH_REQUIRED if c not in df.columns]
    if miss:
        src = ", ".join(sorted(df["source"].astype(str).unique())[:5]) if "source" in df.columns else "torch_*.csv"
        raise SchemaError(f"{table} schema: {src} lacks required column(s) {miss}")
