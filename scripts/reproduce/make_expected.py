#!/usr/bin/env python
"""Build scripts/reproduce/expected.csv from our headline replicas.

GPU replicas results/raw/H1..H3, CPU replicas results/raw/CF1..CF3. For each metric and
(matrix, N) cell the value is the median over the replicas that have the cell.
Usage (repo root):  .venv/bin/python scripts/reproduce/make_expected.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, "results", "raw")


def main():
    mats = M.read_matrices(os.path.join(HERE, "matrices.txt"))
    per = []
    for side, prefix, reps, fn in (("gpu", "gpu", ["H1", "H2", "H3"], M.gpu_cells),
                                   ("cpu", "cpu", ["CF1", "CF2", "CF3"], M.cpu_cells)):
        for r in reps:
            d = os.path.join(RAW, r)
            if not os.path.isdir(d):
                print(f"missing {d}", file=sys.stderr)
                continue
            cells = fn(M.read_csvs(d, prefix, mats))
            cells["rep"] = r
            per.append(cells)
    allc = pd.concat(per, ignore_index=True)
    g = allc.groupby(["side", "matrix", "N", "metric"])["value"]
    out = g.median().to_frame("value").join(g.size().rename("replicas")).reset_index()
    out["N"] = out["N"].astype(int)
    out = out.sort_values(["side", "metric", "matrix", "N"])
    dest = os.path.join(HERE, "expected.csv")
    out.to_csv(dest, index=False, float_format="%.6g")
    print(f"wrote {dest}: {len(out)} rows")
    for (s, m), grp in out.groupby(["side", "metric"]):
        print(f"{s} {m}: cells={len(grp)} geomean={M.geomean(grp['value']):.4f} "
              f"matrices={grp['matrix'].nunique()} replicas(min)={grp['replicas'].min()}")


if __name__ == "__main__":
    main()
