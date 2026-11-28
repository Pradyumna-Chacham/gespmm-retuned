#!/usr/bin/env python3
"""Check that ana/load.py gives identical DataFrames from the CSVs and from Parquet.

    check_parquet_roundtrip.py [--raw results/raw] [--parquet results/parquet] [EXP ...]

Without experiment ids it uses H1, P1, C4c, X16, Z1, FS (GPU, CPU, scaling, traces, cold + graph timing, the largest GPU run);
the ncu, torch, maxagg and traces tables are compared in full. Exit status 1 on the first difference.
Needs pyarrow and a Parquet tree made by scripts/data/to_parquet.py (or fetched by scripts/fetch_results.sh).
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

import pandas as pd  # noqa: E402

from ana import load  # noqa: E402


def both(fn, raw: str, pq: str, *args):
    """Run a loader on the CSVs, then on Parquet."""
    os.environ["GESPMM_PARQUET"] = "0"
    a = fn(raw, *args)
    os.environ["GESPMM_PARQUET"] = "1"
    os.environ["GESPMM_PARQUET_DIR"] = pq
    b = fn(raw, *args)
    return a, b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exps", nargs="*", default=["H1", "P1", "C4c", "X16", "Z1", "FS"])
    ap.add_argument("--raw", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--parquet", default=os.path.join(ROOT, "results", "parquet"))
    a = ap.parse_args()
    if not os.path.isdir(a.parquet):
        sys.exit(f"{a.parquet} not found: run scripts/data/to_parquet.py or scripts/fetch_results.sh first")
    bad = 0

    def check(name, x, y):
        nonlocal bad
        try:
            pd.testing.assert_frame_equal(x, y, check_dtype=True, check_exact=True)
            print(f"ok    {name}: {len(x)} rows, {x.shape[1]} columns")
        except AssertionError as e:
            bad += 1
            print(f"DIFF  {name}: {str(e).splitlines()[0]}")

    for e in a.exps:
        x, y = both(load.load_bench, a.raw, a.parquet, [e])
        check(f"load_bench [{e}]", x, y)
    x, y = both(load.load_bench, a.raw, a.parquet, a.exps)
    check(f"load_bench [{','.join(a.exps)}]", x, y)
    for name, fn in (("load_torch", load.load_torch), ("load_maxagg", load.load_maxagg), ("load_ncu", load.load_ncu),
                     ("load_traces", load.load_traces)):
        x, y = both(fn, a.raw, a.parquet)
        check(name, x, y)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
