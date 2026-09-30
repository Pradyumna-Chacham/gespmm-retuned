#!/usr/bin/env python3
"""Campaign bookkeeping for scripts/run_all.sh, status.sh and resubmit_failed.sh (Must item I-6).

  campaign.py sets     [--datasets results/datasets.csv] [--out scripts/sets]
      Write the deterministic matrix sets the experiments run on (one name per line).
  campaign.py status   <campaign dir>
      Per job: tasks done / running / pending / failed, rows, wrong, oom / unsupported, and the rows
      the analysis will distrust (warm CV > 5% or a throttling clock-event reason). Writes
      <campaign dir>/flagged.csv with those rows.
  campaign.py missing  <campaign dir> <job name>
      Comma-separated array indices whose output is missing (for resubmission); empty if none.

A campaign directory (results/campaign/<run id>/) holds jobs.tsv, one line per submitted job:
  name  jobid  kind  exp  manifest  ntasks  env_file  submitted
kind is gpu | cpu | ncu (arrays, one matrix per task) or single (best, torch, ...).
Standard library only (Python >= 3.8: use the conda env on ARC, whose system python3 is 3.6).
"""
from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CV_LIMIT = 0.05
# NVML clock-event reasons. Thermal / hardware slowdowns (HwSlowdown 0x8, SwThermal 0x20,
# HwThermal 0x40, HwPowerBrake 0x80) are flagged for a re-run. The software power cap (SwPowerCap
# 0x4, the 180 W board limit) is only counted: heavy kernels hit it every time, so it is part of
# the measurement, not noise (the rehearsal saw it on N = 512 autotune configs).
THROTTLE_MASK = 0x8 | 0x20 | 0x40 | 0x80
POWER_CAP = 0x4
JOB_FIELDS = ["name", "jobid", "kind", "exp", "manifest", "ntasks", "env_file", "submitted"]


# ------------------------------------------------------------------------------------------ sets
def read_datasets(path: str) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("M", "nnz"):
            r[k] = int(float(r[k]))
        for k in ("mean_deg", "cov"):
            r[k] = float(r[k])
    return rows


def pick_quantiles(rows: list[dict], key: str, k: int) -> list[dict]:
    """k rows at evenly spaced ranks of `key` (both ends included), deterministic."""
    s = sorted(rows, key=lambda r: (r[key], r["matrix"]))
    if k >= len(s):
        return s
    idx = sorted({round(i * (len(s) - 1) / (k - 1)) for i in range(k)})
    return [s[i] for i in idx]


def make_sets(datasets: str, out: str) -> dict[str, list[str]]:
    rows = read_datasets(datasets)
    names = sorted(r["matrix"] for r in rows)
    pilot = [ln.strip().split("/")[-1] for ln in open(os.path.join(REPO, "scripts/profile/pilot_set.txt"))
             if ln.strip() and not ln.startswith("#")]
    by_nnz = sorted(rows, key=lambda r: (r["nnz"], r["matrix"]))
    snap_rest = [r for r in rows if r["matrix"] not in pilot and not r["matrix"].startswith(("grid_", "size_", "paper_er_", "rmat_"))
                 and r["matrix"] not in ("cora", "citeseer", "pubmed")]
    sub20 = pilot + [r["matrix"] for r in pick_quantiles(snap_rest, "nnz", 6)[1:-1]]  # 20/40/60/80th pct, not the extremes
    big = [r for r in rows if r["nnz"] >= 100_000]
    sets = {
        # X1 X2 X4 X7: everything
        "all": names,
        # X12 repeatability (and X13 cross-generation): the 16 pilot matrices + 4 more SNAP graphs
        # spread over nnz
        "sub20": sub20,
        # X5 view / quick launch-overhead checks: the 30 smallest problems
        "small30": [r["matrix"] for r in by_nnz[:30]],
        # X8 CPU strong scaling: 12 matrices with enough work to scale (nnz >= 1e5), spread over skew
        "scaling12": [r["matrix"] for r in pick_quantiles(big, "cov", 12)],
        # X9 size scaling: the synthetic size sweep, the paper's ER graphs and the d=16 grid
        "sizes": [n for n in names if n.startswith(("size_", "paper_er_", "grid_d16_"))],
        # dress rehearsal: 5 small matrices of different origin and skew
        "mini": ["cora", "ca-HepPh", "grid_d4_cov4", "paper_er_m14_d10", "p2p-Gnutella31"],
        "mini_ncu": ["cora", "grid_d4_cov4"],
        # pilot rehearsal (run_all.sh --pilot): the 16 pilot matrices + the 2 largest, so the paths only
        # big matrices take (OOM at N = 512, int32 overflow skips, long ncu runs) run before the break
        "pilot18": pilot + [r["matrix"] for r in by_nnz[-2:] if r["matrix"] not in pilot],
        "pilot_ncu": ["cora", "web-Google", by_nnz[-1]["matrix"]],
        "pilot_trace": ["web-Google", "wiki-Talk"],
        "pilot_sms": ["web-Google", by_nnz[-2]["matrix"]],
        # X15 GPU strong scaling by SM count (green contexts): 8 matrices with enough work, spread over nnz
        "smscale8": [r["matrix"] for r in pick_quantiles(big, "nnz", 8)],
        # X16 warp timelines: uniform vs skewed, small to large
        "trace6": ["cora", "pubmed", "web-Google", "wiki-Talk", "grid_d16_cov0", "grid_d16_cov4"],
        # X14 locality: 15 square SNAP graphs evenly spread over nnz (1e5..3e7), each also relabeled
        # random / degree / RCM by scripts/data/gen_locality.sh
        "locality15": [r["matrix"] for r in pick_quantiles(
            [r for r in snap_rest + [x for x in rows if x["matrix"] in pilot and x["matrix"] not in ("cora", "citeseer", "pubmed")
                                     and not x["matrix"].startswith(("grid_", "size_", "paper_er_", "rmat_"))]
             if r["M"] == int(float(r.get("K", r["M"]))) and 1e5 <= r["nnz"] <= 3e7], "nnz", 15)],
    }
    missing = [n for s in sets.values() for n in s if n not in names]
    if missing:
        raise SystemExit(f"sets reference unknown matrices: {sorted(set(missing))}")
    os.makedirs(out, exist_ok=True)
    for k, v in sets.items():
        with open(os.path.join(out, f"{k}.txt"), "w") as f:
            f.write(f"# generated by scripts/analysis/campaign.py sets from results/datasets.csv ({len(v)} matrices)\n")
            f.write("\n".join(v) + "\n")
        print(f"{k:10s} {len(v):4d}  -> {os.path.relpath(os.path.join(out, k + '.txt'), REPO)}")
    return sets


# ------------------------------------------------------------------------------------------ jobs
def read_jobs(cdir: str) -> list[dict]:
    path = os.path.join(cdir, "jobs.tsv")
    if not os.path.exists(path):
        raise SystemExit(f"no {path}: nothing submitted for this campaign")
    with open(path) as f:
        return [dict(zip(JOB_FIELDS, ln.rstrip("\n").split("\t"))) for ln in f if ln.strip() and not ln.startswith("#")]


def read_env(path: str) -> dict[str, str]:
    env = {}
    if path and os.path.exists(path):
        for ln in open(path):
            ln = ln.strip()
            if ln.startswith("export ") and "=" in ln:
                k, v = ln[7:].split("=", 1)
                env[k] = v.strip("'")
    return env


def manifest_names(path: str) -> list[str]:
    if not path or path == "-" or not os.path.exists(path):
        return []
    return [os.path.basename(ln.strip())[: -len(".csrbin")] for ln in open(path) if ln.strip()]


def output_of(job: dict, name: str) -> str:
    """The file whose existence means task `name` of this job is finished."""
    raw = os.path.join(REPO, "results", "raw", job["exp"])
    if job["kind"] == "gpu":
        return os.path.join(raw, f"gpu_{name}.csv.done")
    if job["kind"] == "cpu":
        return os.path.join(raw, f"cpu_{name}.csv.done")
    if job["kind"] == "ncu":
        mode = read_env(job["env_file"]).get("MODE", "counters")
        return os.path.join(raw, f"ncu_{mode}_{name}.csv")
    return ""


def done_marker(job: dict) -> str:
    """Single jobs write <campaign dir>/<name>.done themselves."""
    return os.path.join(os.path.dirname(job["env_file"]), "..", f"{job['name']}.done")


def missing_indices(job: dict) -> list[int]:
    return [i for i, n in enumerate(manifest_names(job["manifest"])) if not os.path.exists(output_of(job, n))]


def slurm_states(jobids: list[str]) -> dict[str, Counter]:
    """Per base job id: Counter of task states from sacct (falls back to nothing off-cluster)."""
    out: dict[str, Counter] = {j: Counter() for j in jobids}
    if not jobids:
        return out
    try:
        res = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "JobID,State", "-j", ",".join(jobids)],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return out
    for ln in res.stdout.splitlines():
        if "|" not in ln:
            continue
        jid, state = ln.split("|", 1)
        base = jid.split("_")[0]
        state = state.split()[0] if state else "?"
        if base in out:
            # a pending array shows as one line "123_[4-9%9]": count its tasks
            n = 1
            if "_[" in jid:
                n = 0
                for part in jid.split("_[")[1].split("%")[0].rstrip("]").split(","):
                    a, _, b = part.partition("-")
                    n += (int(b) - int(a) + 1) if b else 1
            out[base][state] += n
    return out


def scan_rows(job: dict, flagged: list) -> Counter:
    c = Counter()
    raw = os.path.join(REPO, "results", "raw", job["exp"])
    prefix = {"gpu": "gpu_", "cpu": "cpu_"}.get(job["kind"])
    if not prefix or not os.path.isdir(raw):
        return c
    for fn in sorted(os.listdir(raw)):
        if not (fn.startswith(prefix) and fn.endswith(".csv")) or fn.endswith(".bench.csv"):
            continue
        with open(os.path.join(raw, fn), newline="") as f:
            for r in csv.DictReader(f):
                c["rows"] += 1
                st = r.get("status", "ok")
                if st != "ok":
                    c[st] += 1
                if r.get("correct") == "0":
                    c["wrong"] += 1
                reasons = r.get("throttle_reasons", "")
                cv = r.get("time_ms_cv", "")
                why = []
                if st == "ok" and r.get("timing_mode") in ("warm", "wall") and cv and float(cv) > CV_LIMIT:
                    why.append(f"cv={float(cv):.3f}")
                if reasons and reasons.lstrip("-").isdigit() and int(reasons) > 0:
                    if int(reasons) & THROTTLE_MASK:
                        why.append(f"throttle=0x{int(reasons):x}")
                    elif int(reasons) & POWER_CAP:
                        c["pcap"] += 1
                if why:
                    c["flagged"] += 1
                    flagged.append([job["exp"], r.get("matrix"), r.get("N"), r.get("variant"), r.get("threads", ""),
                                    r.get("timing_mode"), " ".join(why)])
    return c


def status(cdir: str) -> int:
    all_jobs = read_jobs(cdir)
    states = slurm_states(sorted({j["jobid"] for j in all_jobs}))
    # a resubmission appends a line with the same name: report each name once, over all its job ids
    ids: dict[str, list[str]] = {}
    last: dict[str, dict] = {}
    for j in all_jobs:
        ids.setdefault(j["name"], []).append(j["jobid"])
        last[j["name"]] = j
    jobs = list(last.values())
    flagged: list = []
    hdr = f"{'job':18s} {'jobid':>8s} {'kind':6s} {'done':>9s} {'run':>4s} {'pend':>4s} {'fail':>4s} {'rows':>7s} {'wrong':>5s} {'oom':>4s} {'unsup':>5s} {'pcap':>5s} {'flag':>5s}"
    print(hdr)
    print("-" * len(hdr))
    incomplete = 0
    for j in jobs:
        st = sum((states.get(i, Counter()) for i in ids[j["name"]]), Counter())
        run, pend = st.get("RUNNING", 0), st.get("PENDING", 0)
        # failures of the latest submission only: earlier ones were already resubmitted
        fail = sum(v for k, v in states.get(j["jobid"], Counter()).items()
                   if k in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "CANCELLED"))
        if j["kind"] in ("gpu", "cpu", "ncu"):
            names = manifest_names(j["manifest"])
            ndone = len(names) - len(missing_indices(j))
            done = f"{ndone}/{len(names)}"
            incomplete += ndone < len(names)
        else:
            ok = os.path.exists(done_marker(j))
            done = "yes" if ok else "no"
            incomplete += not ok
        c = scan_rows(j, flagged)
        print(f"{j['name']:18s} {j['jobid'] + ('+' if len(ids[j['name']]) > 1 else ''):>8s} {j['kind']:6s} {done:>9s} {run:4d} {pend:4d} {fail:4d} {c['rows']:7d} "
              f"{c['wrong']:5d} {c['oom']:4d} {c['unsupported']:5d} {c['pcap']:5d} {c['flagged']:5d}")
    if flagged:
        path = os.path.join(cdir, "flagged.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["exp", "matrix", "N", "variant", "threads", "timing_mode", "why"])
            w.writerows(flagged)
        print(f"\n{len(flagged)} flagged rows (warm CV > {CV_LIMIT:.0%} or thermal/hardware slowdown) -> {os.path.relpath(path, REPO)}")
    print("pcap = rows that ran into the board power limit (expected for heavy kernels; not re-run)")
    print(f"\n{len(jobs) - incomplete}/{len(jobs)} jobs complete" + ("" if incomplete else "  -- all done"))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "sets":
        import argparse
        ap = argparse.ArgumentParser(prog="campaign.py sets")
        ap.add_argument("--datasets", default=os.path.join(REPO, "results", "datasets.csv"))
        ap.add_argument("--out", default=os.path.join(REPO, "scripts", "sets"))
        a = ap.parse_args(argv[2:])
        make_sets(a.datasets, a.out)
        return 0
    if cmd == "status" and len(argv) == 3:
        return status(argv[2])
    if cmd == "missing" and len(argv) == 4:
        job = [j for j in read_jobs(argv[2]) if j["name"] == argv[3]]
        if not job:
            raise SystemExit(f"no job named {argv[3]}")
        print(",".join(str(i) for i in missing_indices(job[-1])))
        return 0
    if cmd == "complete" and len(argv) == 3:  # exit 0 iff every job of the campaign is finished
        last = {j["name"]: j for j in read_jobs(argv[2])}
        jobs = list(last.values())
        ok = all((not missing_indices(j)) if j["kind"] in ("gpu", "cpu", "ncu") else os.path.exists(done_marker(j)) for j in jobs)
        return 0 if ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
