#!/usr/bin/env python3
"""Per-matrix best kernel configurations from the autotune sweep (X2), for the experiments that
re-measure "ours, best" (X4 timing modes, X6 Nsight Compute).

  python scripts/analysis/best_configs.py --exp X2 --out results/best_configs [--done FILE]

For every (matrix, N) the fastest correct warm row of our kernels (crc / naive) wins; each matrix
gets <out>/<matrix>.txt with the distinct winning variant labels (one per line, at most one per N;
empty when none of ours ran on it), which gpu_array.sbatch / ncu_array.sbatch append to their
--variants via BEST_DIR. Only matrices whose X2 run finished (<csv>.done) count. Also writes
<out>/best_configs.csv (matrix, N, variant, time_ms_med). Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="X2", help="results/raw/<exp> holds the autotune rows")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "best_configs"))
    ap.add_argument("--done", default="", help="touch this file on success (campaign bookkeeping)")
    a = ap.parse_args()

    best: dict[tuple[str, int], tuple[float, str]] = {}
    seen: set[str] = set()
    files = sorted(glob.glob(os.path.join(REPO, "results", "raw", a.exp, "gpu_*.csv")))
    for path in files:
        if not os.path.exists(path + ".done"):  # still running (or died): no verdict for this matrix yet
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                seen.add(r.get("matrix", ""))
                if (r.get("kernel") not in ("crc", "naive") or r.get("status") != "ok" or r.get("correct") != "1"
                        or r.get("timing_mode", "warm") != "warm" or r.get("variant") in ("", "selector")):
                    continue
                try:
                    t = float(r["time_ms_med"])
                except (KeyError, ValueError):
                    continue
                key = (r["matrix"], int(r["N"]))
                if key not in best or t < best[key][0]:
                    best[key] = (t, r["variant"])
    if not best:
        print(f"no autotune rows in results/raw/{a.exp}")
        return 1

    os.makedirs(a.out, exist_ok=True)
    # every matrix X2 finished gets a file, empty if none of our configs ran (e.g. all oom), so the
    # array scripts can tell "no winner" from "X2 not done yet"
    per_matrix: dict[str, list[str]] = {m: [] for m in seen if m}
    for (m, n), (t, v) in sorted(best.items()):
        if v not in per_matrix[m]:
            per_matrix[m].append(v)
    for m, vs in per_matrix.items():
        with open(os.path.join(a.out, f"{m}.txt"), "w") as f:
            f.write("".join(v + "\n" for v in vs))
    with open(os.path.join(a.out, "best_configs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "N", "variant", "time_ms_med"])
        for (m, n), (t, v) in sorted(best.items()):
            w.writerow([m, n, v, f"{t:.6g}"])
    nv = sum(len(v) for v in per_matrix.values())
    print(f"{len(per_matrix)} matrices, {len(best)} (matrix, N) winners, {nv} distinct configs -> {a.out}")
    if a.done:
        open(a.done, "w").close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
