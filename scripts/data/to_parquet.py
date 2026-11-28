#!/usr/bin/env python3
"""Convert results/raw (CSV, Nsight Compute exports, per-warp traces) to Parquet (zstd) for the data release.

Tables (one directory each, partitioned by experiment = the folder under results/raw/):
  gpu      benchmark rows of every file whose backend is not cpu           <out>/gpu/exp=<folder>/part-0.parquet
  cpu      benchmark rows of the CPU files (backend == cpu)
  ncu      Nsight Compute counters per (exp, mode, matrix, variant, N), as built by ana/ncu.py (the wide raw exports
           and the .ncu-rep reports are not converted: every analysis reads this table)
  torch    GCN benchmark rows (torch_*.csv)
  maxagg   max-aggregation rows (maxagg*.csv)
  traces   per-warp timeline summaries (ana/trace.py; the .trace binaries themselves are not converted)
The gpu / cpu / torch / maxagg tables hold the CSV rows exactly as written (plus `source`, the CSV path relative to
raw/, and the filled-in `exp_id`), so ana/load.py produces the same DataFrames from either format.
Files that are not benchmark tables (perf.csv, stream.csv, ablation.csv, the O5g loss logs, env.txt, SASS dumps) are
not converted; the small ones belong in git. Everything written is listed in SHA256SUMS (sha256sum format) and
manifest.json. With --tar the directory is also packed into results-parquet.tar (next to OUT_DIR) with results-parquet.tar.sha256: the two release assets.

Usage: to_parquet.py [OUT_DIR] [--raw results/raw] [--tar]      (OUT_DIR default: dist/results-parquet)
Needs pyarrow (not installed in the project venv at the time of writing); the malformed-data check of
ana/schema.py runs first, so a table that fails the schema is never converted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

import pandas as pd  # noqa: E402

from ana import load, ncu, schema, trace  # noqa: E402


def part_name(rel: str) -> str:
    """Partition key of a path relative to raw/: its top-level folder ('_root' for files directly in raw/)."""
    return rel.split("/")[0] if "/" in rel else "_root"


def write(df: pd.DataFrame, out: str, table: str, exp: str, manifest: dict) -> None:
    d = os.path.join(out, table, f"exp={exp}")
    os.makedirs(d, exist_ok=True)
    df = df.reset_index(drop=True)
    df.to_parquet(os.path.join(d, "part-0.parquet"), engine="pyarrow", compression="zstd", index=False)
    t = manifest["tables"].setdefault(table, {"rows": 0, "partitions": 0})
    t["rows"] += len(df)
    t["partitions"] += 1


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", default=os.path.join(ROOT, "dist", "results-parquet"))
    ap.add_argument("--raw", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--tar", action="store_true", help="also write results-parquet.tar and .tar.sha256 next to OUT_DIR")
    a = ap.parse_args()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        sys.exit("to_parquet.py needs pyarrow (pip install pyarrow); it is not installed in this environment")
    if os.path.exists(a.out) and os.listdir(a.out):
        sys.exit(f"{a.out} exists and is not empty: remove it first (the conversion never merges into an old tree)")
    os.makedirs(a.out, exist_ok=True)
    manifest: dict = {"raw_root": os.path.relpath(a.raw, ROOT), "pyarrow": pyarrow.__version__, "tables": {}}

    bench = load.read_bench_csvs(a.raw)
    schema.validate_bench(bench[bench["matrix"].notna()])  # fail before writing anything
    bench = bench.copy()
    bench["_cpu"] = bench.groupby("source")["backend"].transform(lambda s: (s == "cpu").all())  # a file is wholly cpu or not
    for (cpu, exp), g in bench.groupby(["_cpu", bench["source"].map(part_name)], sort=True):
        write(g.drop(columns="_cpu"), a.out, "cpu" if cpu else "gpu", exp, manifest)

    for table, pattern in (("torch", "torch_*.csv"), ("maxagg", "maxagg*.csv")):
        d = load.read_aux_csvs(a.raw, pattern)
        if d.empty:
            continue
        if table == "torch":
            schema.validate_torch(d)
        for exp, g in d.groupby(d["source"].map(part_name), sort=True):
            write(g, a.out, table, exp, manifest)

    nc = ncu.load_ncu(a.raw)
    schema.validate_ncu(nc, a.raw)
    for exp, g in nc.groupby("exp", sort=True):
        write(g, a.out, "ncu", exp, manifest)

    tr = trace.load_all(a.raw)
    if not tr.empty:
        tr = tr.copy()
        tr["path"] = tr["path"].map(lambda p: os.path.relpath(p, a.raw))  # load.load_traces re-joins it with raw_root
        for exp, g in tr.groupby(tr["path"].map(part_name), sort=True):
            write(g, a.out, "traces", exp, manifest)

    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    files = sorted(os.path.relpath(os.path.join(dp, fn), a.out) for dp, _, fns in os.walk(a.out) for fn in fns if fn != "SHA256SUMS")
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for rel in files:
            f.write(f"{sha256(os.path.join(a.out, rel))}  {rel}\n")
    print(f"wrote {len(files)} files under {a.out}: " + ", ".join(f"{t} {v['rows']} rows" for t, v in sorted(manifest["tables"].items())))

    if a.tar:
        tar = os.path.join(os.path.dirname(os.path.abspath(a.out)), "results-parquet.tar")
        with tarfile.open(tar, "w") as t:  # Parquet is already compressed
            for rel in files + ["SHA256SUMS"]:
                t.add(os.path.join(a.out, rel), arcname=rel)
        with open(tar + ".sha256", "w") as f:
            f.write(f"{sha256(tar)}  {os.path.basename(tar)}\n")
        print(f"wrote {tar} and {tar}.sha256")


if __name__ == "__main__":
    main()
