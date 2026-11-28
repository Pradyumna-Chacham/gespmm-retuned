#!/usr/bin/env python3
"""Check scripts/analysis/queries.sql against the Python pipeline (ana.load / ana.derive, i.e. analyze.py's tables).

    check_queries.py [--engine auto|duckdb|sqlite] [--raw results/raw] [--parquet results/parquet]
                     [--tol 1e-9] [--reference-final results/analysis_final/full/tables]

Four checks, each run on its own experiment set (the SQL reads the experiments from the table sel_exps):
  T1   final GPU campaign (FS, H1, fin_*)      per-N geomean speedups, matrices, pairs
  T3   CPU runs Y7 + Y8                         GFLOPS per variant at N = 512, speedup, MKL ratio
  F9   CPU runs Y7 + Y8                         speedup over one thread, per matrix and thread count
  F13  held-out runs Y2 + Y10                   measured selector / rulebook / auto quality (the part of F13 that is a query)
The expected values come from running ana.load.load_bench + ana.derive.{gpu_table, cpu_table} and the same arithmetic as
ana/figures.py; for T1 they are also compared with the --reference-final T1_speedups_raw.csv that analyze.py wrote.
Engines: duckdb reads results/parquet through part A of queries.sql (or the CSV frame if there is no Parquet tree);
sqlite (always available) runs part B on a table built from the CSVs, with median / regexp_matches / ln / exp supplied
by Python. DuckDB is the engine the SQL is written for; a sqlite pass checks the logic, not DuckDB's dialect.
Exit status 1 if any value differs by more than --tol (relative).
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sqlite3
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ana import derive, load, stats  # noqa: E402

SQL = os.path.join(ROOT, "scripts", "analysis", "queries.sql")
RAW_COLS = ["exp_id", "backend", "matrix", "N", "variant", "kernel", "cf", "rpb", "threads", "simd", "timing_mode", "ts", "device",
            "correct", "status", "time_ms_med", "time_ms_cv", "nnz", "imbalance"]
CHECKS = {
    "T1": ["FS", "H1", "fin_F25", "fin_F27", "fin_F27b", "fin_F28", "fin_G6"],
    "T3": ["Y7", "Y8"],
    "F9": ["Y7", "Y8"],
    "F13": ["Y2", "Y10"],
}


# ------------------------------------------------------------------ SQL file
def split_sql(text: str) -> tuple[list[str], list[str]]:
    """(part A statements, part B statements); comments removed, split at semicolons."""
    parts = {"A": [], "B": []}
    cur = None
    for chunk in re.split(r"^-- @@ part ([AB]).*$", text, flags=re.M):
        if chunk in ("A", "B"):
            cur = chunk
        elif cur:
            body = "\n".join(l for l in chunk.splitlines() if not l.strip().startswith("--"))
            parts[cur] += [s.strip() for s in body.split(";") if s.strip()]
    return parts["A"], parts["B"]


class Engine:
    def run(self, sql: str): ...
    def query(self, sql: str) -> pd.DataFrame: ...


class SQLiteEngine(Engine):
    name = "sqlite"

    def __init__(self, raw: pd.DataFrame):
        self.con = sqlite3.connect(":memory:")
        c = self.con

        class Median:
            def __init__(self): self.v = []
            def step(self, x):
                if x is not None:
                    self.v.append(x)
            def finalize(self): return statistics.median(self.v) if self.v else None
        c.create_aggregate("median", 1, Median)
        c.create_function("ln", 1, lambda x: math.log(x) if x is not None and x > 0 else None, deterministic=True)
        c.create_function("exp", 1, lambda x: math.exp(x) if x is not None else None, deterministic=True)
        c.create_function("regexp_matches", 2, lambda s, p: int(bool(s is not None and re.search(p, s))), deterministic=True)
        raw.to_sql("raw_bench", c, index=False)

    def run(self, sql: str) -> None:
        self.con.execute(sql)

    def query(self, sql: str) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.con)


class DuckEngine(Engine):
    name = "duckdb"

    def __init__(self, raw: pd.DataFrame | None, parquet: str | None):
        import duckdb
        self.con = duckdb.connect()
        self.parquet = parquet
        self.raw = raw

    def run(self, sql: str) -> None:
        self.con.execute(sql)

    def query(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()


# ------------------------------------------------------------------ Python reference
def reference_frames(raw_root: str, exps: list[str]) -> pd.DataFrame:
    df = load.load_bench(raw_root)
    df = df[df["exp"].isin(exps)]
    return load.main_rows(df)


def ref_t1(df: pd.DataFrame) -> pd.DataFrame:
    gt = derive.gpu_table(df)
    rows = []
    for n, d in gt.groupby("N"):
        r = {"N": int(n), "matrices": int(d["matrix"].nunique()), "pairs": int(np.isfinite(d["sp_tuned_vs_cusparse"]).sum())}
        for key, col in (("tuned_vs_cusparse_best", "sp_tuned_vs_cusparse"), ("authors_cf2_vs_cusparse_best", "sp_legacy2_vs_cusparse"),
                         ("tuned_vs_authors_cf2", "sp_tuned_vs_legacy2"), ("tuned_vs_ours_paper_cfg", "sp_tuned_vs_paper"),
                         ("ours_vs_authors_same_cfg", "sp_ours_vs_legacy_same_cfg"), ("tuned_row_vs_cusparse_best", "sp_row_vs_cusparse")):
            r[key] = stats.geomean(d[col])
        rows.append(r)
    return pd.DataFrame(rows)


def ref_t3(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ct = derive.cpu_table(df)
    d = ct[ct["N"] == 512].copy()
    for c in ("serial", "static", "dynamic", "guided", "blocked_best", "simd256", "simd0", "mkl"):
        d[f"gf_{c}"] = 2 * d["nnz"] * 512 / (d[f"t_{c}"] * 1e6)
    d["speedup_16t"] = d["t_serial"] / d["t_omp_best"]
    d["omp_over_mkl"] = d["t_omp_best"] / d["t_mkl"]
    summ = {"cpu_speedup_sixteen": stats.geomean(d["speedup_16t"]), "mkl_vs_omp": stats.geomean(d["omp_over_mkl"])}
    cols = ["matrix", "gf_serial", "gf_static", "gf_dynamic", "gf_guided", "gf_blocked_best", "gf_simd256", "gf_simd0", "gf_mkl",
            "imb_static", "imb_dynamic", "speedup_16t", "omp_over_mkl"]
    return d[cols].sort_values("matrix").reset_index(drop=True), summ


def ref_f9(df: pd.DataFrame) -> pd.DataFrame:
    """The data behind F9 (f9_cpu_scaling), without the Amdahl fit."""
    c = derive.pooled(df, "cpu", "wall")
    c = c[c["variant"].isin(["omp:dynamic:64", "omp:static:0"])]
    sweep = c.groupby(["matrix", "N"])["threads"].nunique()
    keep = set(sweep[sweep >= 4].index)
    c = c[[(m, n) in keep for m, n in zip(c["matrix"], c["N"])]]
    rows = []
    for m in sorted({m for m, _ in keep}):
        s = c[(c["matrix"] == m) & (c["variant"] == "omp:dynamic:64")].sort_values("threads")
        s = s[s["N"] == s["N"].max()]
        t1 = s[s["threads"] == 1]["t"]
        if t1.empty:
            continue
        rows.append(pd.DataFrame({"matrix": m, "N": s["N"].values, "threads": s["threads"].values, "t": s["t"].values,
                                  "speedup": (t1.iloc[0] / s["t"]).values}))
    return pd.concat(rows, ignore_index=True)


def ref_f13(df: pd.DataFrame) -> pd.DataFrame:
    gt = derive.gpu_table(df)
    meas = df[df["valid"] & df["variant"].isin(["selector", "rulebook", "auto"]) & df["exp"].astype(str).str.endswith("10")]
    t_gt = gt.set_index(["matrix", "N"])["t_tuned"]
    t_cu = gt.set_index(["matrix", "N"])["t_cusparse_best"]
    rows = []
    for v in ("auto", "rulebook", "selector"):
        mv = meas[meas["variant"] == v]
        if mv.empty:
            continue
        q = pd.Series([t_gt.get((m, int(n)), np.nan) / t for m, n, t in zip(mv["matrix"], mv["N"], mv["time_ms_med"])]).dropna()
        q = q[np.isfinite(q)]
        cus = pd.Series([t_cu.get((m, int(n)), np.nan) / t for m, n, t in zip(mv["matrix"], mv["N"], mv["time_ms_med"])]).dropna()
        rows.append({"variant": v, "n": len(q), "measured": stats.geomean(q), "vs_cusparse": stats.geomean(cus[np.isfinite(cus)])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ comparison
def compare(name: str, sql_df: pd.DataFrame, ref: pd.DataFrame, keys: list[str], tol: float) -> int:
    """Number of mismatching cells between two tables joined on `keys` (NaN equals NaN)."""
    a = sql_df.sort_values(keys).reset_index(drop=True)
    b = ref.sort_values(keys).reset_index(drop=True)
    bad = 0
    if len(a) != len(b):
        print(f"FAIL  {name}: {len(a)} rows from SQL, {len(b)} from Python")
        return 1
    for k in keys:
        if not (a[k].astype(str).values == b[k].astype(str).values).all() and not np.allclose(
                pd.to_numeric(a[k], errors="coerce"), pd.to_numeric(b[k], errors="coerce"), equal_nan=True):
            print(f"FAIL  {name}: key column {k} differs")
            return 1
    worst = 0.0
    for c in b.columns:
        if c in keys:
            continue
        if c not in a.columns:
            print(f"FAIL  {name}: column {c} missing from the SQL result")
            bad += 1
            continue
        x, y = pd.to_numeric(a[c], errors="coerce").to_numpy(float), pd.to_numeric(b[c], errors="coerce").to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        rel = np.abs(x - y) / np.maximum(np.abs(y), 1e-300)
        mism = ~both_nan & ~(rel <= tol)
        if mism.any():
            bad += int(mism.sum())
            i = int(np.argmax(mism))
            print(f"FAIL  {name}.{c}: {int(mism.sum())} cells differ, e.g. row {i}: SQL {x[i]!r} vs Python {y[i]!r}")
        elif (~both_nan).any():
            worst = max(worst, float(np.nanmax(np.where(both_nan, 0, rel))))
    if not bad:
        print(f"ok    {name}: {len(b)} rows x {len(b.columns) - len(keys)} columns, max relative difference {worst:.1e}")
    return 1 if bad else 0


def set_exps(eng: Engine, exps: list[str]) -> None:
    eng.run("DELETE FROM sel_exps")
    for e in exps:
        eng.run("INSERT INTO sel_exps VALUES ('" + e.replace("'", "''") + "')")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", choices=["auto", "duckdb", "sqlite"], default="auto")
    ap.add_argument("--raw", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--parquet", default=os.path.join(ROOT, "results", "parquet"))
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--reference-final", default=os.path.join(ROOT, "results", "analysis_final", "full", "tables"),
                    help="analyze.py tables of the final campaign: T1_speedups_raw.csv is compared with the Python reference")
    a = ap.parse_args()

    engine = a.engine
    if engine == "auto":
        try:
            import duckdb  # noqa: F401
            engine = "duckdb"
        except ImportError:
            engine = "sqlite"
            print("duckdb is not installed: running the portable part of queries.sql on SQLite instead")
    part_a, part_b = split_sql(open(SQL).read())
    all_exps = sorted({e for v in CHECKS.values() for e in v})

    raw = load.read_bench_csvs(a.raw)
    raw = raw[raw["exp_id"].astype(str).isin(all_exps)]
    raw = raw[[c for c in RAW_COLS if c in raw.columns]].copy()

    if engine == "sqlite":
        eng: Engine = SQLiteEngine(raw)
    else:
        eng = DuckEngine(raw, a.parquet)
        if os.path.isdir(a.parquet):
            os.chdir(ROOT)  # part A uses paths relative to the repository root
            for s in part_a:
                eng.run(s)
        else:
            eng.con.register("raw_bench", raw)
            print(f"{a.parquet} not found: duckdb reads the CSV frame instead of Parquet")
    for s in part_b:
        if not s.lstrip().upper().startswith("SELECT"):
            eng.run(s)

    bad = 0
    # T1
    set_exps(eng, CHECKS["T1"])
    ref = ref_t1(reference_frames(a.raw, CHECKS["T1"]))
    bad += compare("T1", eng.query("SELECT * FROM q_t1"), ref, ["N"], a.tol)
    t1_csv = os.path.join(a.reference_final, "T1_speedups_raw.csv")
    if os.path.exists(t1_csv):
        bad += compare("T1 (Python reference vs analyze.py's T1_speedups_raw.csv)", ref, pd.read_csv(t1_csv)[list(ref.columns)], ["N"], a.tol)
    # T3 and F9
    set_exps(eng, CHECKS["T3"])
    df = reference_frames(a.raw, CHECKS["T3"])
    r3, summ = ref_t3(df)
    bad += compare("T3", eng.query("SELECT * FROM q_t3"), r3, ["matrix"], a.tol)
    s3 = eng.query("SELECT * FROM q_t3_summary")
    bad += compare("T3 summary", s3.assign(k=0), pd.DataFrame([summ]).assign(k=0), ["k"], a.tol)
    bad += compare("F9", eng.query("SELECT * FROM q_f9"), ref_f9(df), ["matrix", "threads"], a.tol)
    # F13
    set_exps(eng, CHECKS["F13"])
    bad += compare("F13", eng.query("SELECT * FROM q_f13"), ref_f13(reference_frames(a.raw, CHECKS["F13"])), ["variant"], a.tol)
    print(f"engine: {engine}; {'all checks passed' if not bad else f'{bad} mismatching cells'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
