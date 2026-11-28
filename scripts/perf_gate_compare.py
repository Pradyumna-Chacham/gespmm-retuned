#!/usr/bin/env python3
"""Compare a perf-gate run with the stored baseline (stdlib only).

  perf_gate_compare.py --run DIR [--baseline results/perf_baseline/perf_baseline.csv] [--make-baseline]
                       [--geomean-limit 1.03] [--cell-limit 1.10] [--report FILE]

DIR holds bench_gpu CSVs (gpu_*.csv) with variants auto and cusparse. The warm median time (time_ms_med,
timing_mode == warm) of "auto" is compared per (matrix, N); cusparse is shown as a same-run drift reference.
Exit 0 = pass (or baseline written), 1 = regression / incomplete / incorrect run, 2 = usage or input error.
Fails when the geometric mean of auto current/baseline exceeds --geomean-limit (default 1.03 = +3 %), when any
cell exceeds --cell-limit (default 1.10 = +10 %), when a baseline cell is missing from the run, or when a
run row is not status ok / correct 1.
"""
import argparse
import csv
import glob
import math
import os
import statistics
import sys

BASE_FIELDS = ["matrix", "N", "auto_ms", "cusparse_ms", "device", "git_commit", "run_id"]


def read_run(run_dir):
    """-> (cells {(matrix, N): {"auto": ms, "cusparse": ms}}, problems [str], meta {device, git_commit, run_id})."""
    files = sorted(glob.glob(os.path.join(run_dir, "gpu_*.csv")))
    if not files:
        raise SystemExit(f"perf_gate: no gpu_*.csv in {run_dir}")
    samples, problems, meta = {}, [], {"device": "", "git_commit": "", "run_id": ""}
    for path in files:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                v = r.get("variant", "")
                key = "auto" if v == "auto" else "cusparse" if v in ("cusparse", "cusparse_default") else None
                if key is None or r.get("timing_mode") != "warm":
                    continue
                cell = (r["matrix"], int(r["N"]))
                if r.get("status") != "ok" or str(r.get("correct", "1")) not in ("1", "1.0"):
                    problems.append(f"{cell[0]} N={cell[1]} {v}: status={r.get('status')} correct={r.get('correct')}")
                    continue
                samples.setdefault(cell, {}).setdefault(key, []).append(float(r["time_ms_med"]))
                for k in meta:
                    meta[k] = meta[k] or r.get(k, "")
    cells = {c: {k: statistics.median(v) for k, v in d.items()} for c, d in samples.items()}
    return cells, problems, meta


def read_baseline(path):
    with open(path, newline="") as f:
        return {(r["matrix"], int(r["N"])): {"auto": float(r["auto_ms"]), "cusparse": float(r["cusparse_ms"] or "nan")}
                for r in csv.DictReader(f)}


def write_baseline(path, cells, meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BASE_FIELDS)
        for (m, n), d in sorted(cells.items()):
            if "auto" in d:
                w.writerow([m, n, f"{d['auto']:.6g}", f"{d.get('cusparse', float('nan')):.6g}", meta["device"],
                            meta["git_commit"], meta["run_id"]])


def compare(base, cells, geo_limit, cell_limit):
    rows, fails = [], []
    for key in sorted(base):
        b = base[key]["auto"]
        cur = cells.get(key, {}).get("auto")
        if cur is None:
            fails.append(f"missing in run: {key[0]} N={key[1]}")
            rows.append((key, b, None, None, None, "MISSING"))
            continue
        ratio = cur / b
        cs_b, cs_c = base[key]["cusparse"], cells[key].get("cusparse")
        drift = cs_c / cs_b if cs_c and cs_b == cs_b else None
        flag = "FAIL" if ratio > cell_limit else ""
        if flag:
            fails.append(f"{key[0]} N={key[1]}: auto {ratio:.3f}x baseline (limit {cell_limit:.2f})")
        rows.append((key, b, cur, ratio, drift, flag))
    ratios = [r[3] for r in rows if r[3] is not None]
    geo = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else float("nan")
    if ratios and geo > geo_limit:
        fails.append(f"geomean auto {geo:.4f}x baseline (limit {geo_limit:.2f})")
    return rows, geo, fails


def render(rows, geo, fails, geo_limit, cell_limit):
    out = [f"{'matrix':<24}{'N':>5}{'base ms':>11}{'now ms':>11}{'auto now/base':>15}{'cusparse now/base':>19}  flag"]
    for (m, n), b, cur, ratio, drift, flag in rows:
        out.append(f"{m:<24}{n:>5}{b:>11.4f}{(f'{cur:.4f}' if cur is not None else '-'):>11}"
                   f"{(f'{ratio:.3f}' if ratio is not None else '-'):>15}"
                   f"{(f'{drift:.3f}' if drift is not None else '-'):>19}  {flag}")
    out.append(f"geomean auto now/base = {geo:.4f}  (limit {geo_limit:.2f}; per-cell limit {cell_limit:.2f})")
    out.append("RESULT: " + ("FAIL" if fails else "PASS"))
    out += [f"  - {x}" for x in fails]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="directory with the run's gpu_*.csv files")
    ap.add_argument("--baseline", default="results/perf_baseline/perf_baseline.csv")
    ap.add_argument("--make-baseline", action="store_true", help="write --baseline from the run instead of comparing")
    ap.add_argument("--geomean-limit", type=float, default=1.03)
    ap.add_argument("--cell-limit", type=float, default=1.10)
    ap.add_argument("--report", help="also write the table here")
    a = ap.parse_args(argv)
    cells, problems, meta = read_run(a.run)
    if a.make_baseline:
        if problems:
            print("perf_gate: refusing to write a baseline from a run with bad rows:\n  " + "\n  ".join(problems))
            return 1
        write_baseline(a.baseline, cells, meta)
        print(f"perf_gate: baseline with {sum('auto' in d for d in cells.values())} cells written to {a.baseline}")
        return 0
    if not os.path.exists(a.baseline):
        print(f"perf_gate: no baseline at {a.baseline} (take one with --make-baseline)", file=sys.stderr)
        return 2
    rows, geo, fails = compare(read_baseline(a.baseline), cells, a.geomean_limit, a.cell_limit)
    fails += [f"bad run row: {p}" for p in problems]
    text = render(rows, geo, fails, a.geomean_limit, a.cell_limit)
    print(text)
    if a.report:
        with open(a.report, "w") as f:
            f.write(text + "\n")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
