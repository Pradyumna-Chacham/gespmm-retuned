#!/usr/bin/env python3
"""Generate results/EXPERIMENTS.md: one row per experiment folder under results/raw/.

Facts (rows, matrices, commits, hosts, Slurm jobs, date range, device, file kinds) are read from the
`*.meta.jsonl` sidecars and the files themselves. What only a person knows (the question the run answered, the
D-entry, the figures / tables it feeds, status, extra Slurm ids) comes from results/experiments.yaml, a
hand-written file in a small YAML subset:

    H1:
      question: "Held-out final GPU campaign, 118 matrices x N in {16,...,512}"
      status: current                  # current | pilot | superseded by <id> | smoke | unknown
      d: ["D-198"]
      feeds: ["T1", "F13"]
      jobs: ["349602"]                 # optional, merged with the jobs found in the sidecars
      note: "..."                      # optional

(two-space indent, one `key: value` per line, values are plain words or JSON strings / lists). A field that is
missing is printed as "unknown". Folders without an entry are listed with status "unknown" and reported on stderr.

Usage: make_experiment_index.py [--raw results/raw] [--yaml results/experiments.yaml] [--out results/EXPERIMENTS.md]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

import pandas as pd

BENCH_COLS = ["backend", "matrix", "N", "status", "device", "ts", "host", "git_commit", "run_id", "variant"]
FIELDS = ("question", "status", "d", "feeds", "jobs", "note")


def parse_yaml(path: str) -> dict[str, dict]:
    """The restricted YAML subset described in the module docstring."""
    out: dict[str, dict] = {}
    cur = None
    if not os.path.exists(path):
        return out
    for n, line in enumerate(open(path), 1):
        raw = line.rstrip("\n")
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw.startswith(" "):
            m = re.fullmatch(r"([^\s:#][^:#]*):\s*(#.*)?", raw)
            if not m:
                raise SystemExit(f"{path}:{n}: expected `<experiment id>:` at column 0")
            cur = out.setdefault(m.group(1).strip(), {})
            continue
        m = re.fullmatch(r"\s+(\w+):\s*(.*?)\s*", raw)
        if not m or cur is None:
            raise SystemExit(f"{path}:{n}: expected `  key: value` under an experiment id")
        key, val = m.groups()
        if val.startswith(("[", '"')):
            m2 = re.match(r'(\[.*\]|".*")\s*(#.*)?$', val)
            try:
                cur[key] = json.loads(m2.group(1))
            except (AttributeError, json.JSONDecodeError):
                raise SystemExit(f"{path}:{n}: value of `{key}` is not valid JSON ({val})")
        else:
            cur[key] = re.sub(r"\s+#.*$", "", val)
        if key not in FIELDS:
            raise SystemExit(f"{path}:{n}: unknown field `{key}` (allowed: {', '.join(FIELDS)})")
    return out


def _count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def scan(exp_dir: str, raw_root: str) -> dict:
    """Facts for one experiment folder (or, for loose files in raw/, a pseudo folder holding just those)."""
    info = dict(rows=0, matrices=set(), commits=set(), hosts=set(), jobs=set(), dates=[], devices=set(), kinds=collections.Counter(),
                backends=set(), statuses=collections.Counter(), files=0)
    if os.path.isfile(exp_dir):  # raw/e4_sanity.csv
        paths = [exp_dir]
    else:
        paths = [p for p in sorted(glob.glob(os.path.join(exp_dir, "**", "*"), recursive=True)) if os.path.isfile(p)]
    for p in paths:
        base = os.path.basename(p)
        info["files"] += 1
        if base.endswith(".meta.jsonl"):
            for line in open(p):
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k, dst in (("git_commit", "commits"), ("host", "hosts"), ("slurm_job", "jobs"), ("device", "devices")):
                    if m.get(k) not in (None, "", "unknown"):
                        info[dst].add(str(m[k]))
                if m.get("ts"):
                    info["dates"].append(str(m["ts"])[:10])
            continue
        if base.endswith(".trace"):
            info["kinds"]["trace"] += 1
            mm = re.match(r"(.+?)__", base)
            if mm:
                info["matrices"].add(mm.group(1))
            continue
        if base == "env.txt" or base.endswith(".env.txt"):  # perf / STREAM / G5 runs have no sidecar: date, host, commit are in env.txt
            for line in open(p, errors="replace").read().splitlines()[:6]:
                k, _, v = line.partition(":")
                v = v.strip()
                if k == "date" and re.match(r"\d{4}-\d\d-\d\d", v):
                    info["dates"].append(v[:10])
                elif k == "host" and v:
                    info["hosts"].add(v)
                elif k == "commit" and v:
                    info["commits"].add(v)
            continue
        if not base.endswith(".csv"):
            continue
        if base.startswith("ncu_") and not base.endswith(".bench.csv"):
            info["kinds"]["ncu"] += 1
            info["rows"] += max(_count_lines(p) - 2, 0)
            info["matrices"].add(base[:-4].split("_", 2)[-1])
            continue
        if base.endswith(".bench.csv"):
            info["kinds"]["ncu-bench"] += 1  # the timing run next to an ncu run (profile mode); not an analysis input
            continue
        if base.startswith("torch_"):
            d = pd.read_csv(p)
            info["kinds"]["torch"] += 1
            info["rows"] += len(d)
            if "graph" in d:
                info["matrices"].update(d["graph"].dropna().astype(str))
            for c, dst in (("git_commit", "commits"), ("host", "hosts"), ("device", "devices")):
                if c in d:
                    info[dst].update(d[c].dropna().astype(str))
            if "ts" in d:
                info["dates"].extend(d["ts"].dropna().astype(str).str[:10])
            continue
        if base.startswith("maxagg"):
            info["kinds"]["maxagg"] += 1
            info["rows"] += len(pd.read_csv(p))
            continue
        head = pd.read_csv(p, nrows=0).columns
        if "backend" in head and "matrix" in head:
            d = pd.read_csv(p, usecols=[c for c in BENCH_COLS if c in head], low_memory=False)
            info["rows"] += len(d)
            info["matrices"].update(d["matrix"].dropna().astype(str))
            info["backends"].update(d["backend"].dropna().astype(str))
            if "status" in d:
                info["statuses"].update(d["status"].fillna("?").astype(str))
            for c, dst in (("git_commit", "commits"), ("host", "hosts"), ("device", "devices")):
                if c in d:
                    info[dst].update(d[c].dropna().astype(str))
            if "ts" in d:
                info["dates"].extend(d["ts"].dropna().astype(str).str[:10])
            info["kinds"]["bench"] += 1
        else:
            info["kinds"]["other-csv"] += 1  # perf.csv, stream.csv, ablation.csv, loss logs: described in the YAML note
            info["rows"] += max(_count_lines(p) - 1, 0)
    return info


def short_device(d: set[str]) -> str:
    names = sorted({re.sub(r"^(NVIDIA\s+)?(GeForce\s+|Quadro\s+)?", "", x) for x in d})
    return ", ".join(names) if names else "-"


def fmt_list(vals, limit=3) -> str:
    vals = sorted(vals)
    if not vals:
        return "-"
    return ", ".join(vals[:limit]) + (f" (+{len(vals) - limit})" if len(vals) > limit else "")


def cell(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def build(raw: str, yml: str) -> tuple[str, list[str]]:
    meta = parse_yaml(yml)
    entries = sorted(e for e in os.listdir(raw) if not e.startswith("."))
    rows, warn = [], []
    seen = set()
    for e in entries:
        p = os.path.join(raw, e)
        key = e[:-4] if os.path.isfile(p) and e.endswith(".csv") else e
        if os.path.isfile(p) and not e.endswith(".csv"):
            continue
        info = scan(p, raw)
        if info["files"] == 0:
            continue
        y = meta.get(key)
        seen.add(key)
        if y is None:
            warn.append(f"no entry in {yml} for {key}")
            y = {}
        jobs = sorted(info["jobs"] | set(map(str, y.get("jobs", []))), key=lambda s: (len(s), s))
        dates = sorted(set(info["dates"]))
        kinds = ", ".join(f"{k}:{v}" if v > 1 else k for k, v in sorted(info["kinds"].items()))
        be = "/".join(sorted(info["backends"])) or "-"
        rows.append(dict(
            id=key, status=y.get("status", "unknown"), question=y.get("question", "unknown"), d=", ".join(y.get("d", [])) or "unknown",
            feeds=", ".join(y.get("feeds", [])) or ("none" if "feeds" in y else "unknown"), jobs=", ".join(jobs) if jobs else "unknown",
            rows=info["rows"], matrices=len(info["matrices"]), commits=fmt_list(info["commits"], 2), hosts=fmt_list(info["hosts"], 3),
            dates=(dates[0] if len(dates) == 1 else f"{dates[0]} .. {dates[-1]}") if dates else "unknown",
            device=short_device(info["devices"]), backend=be, kinds=kinds or "-", note=y.get("note", ""), files=info["files"]))
    for k in meta:
        if k not in seen:
            warn.append(f"{yml} lists {k} but there is no such folder under {raw} (kept in the table as 'not in results/raw')")
            y = meta[k]
            rows.append(dict(id=k, status=y.get("status", "unknown"), question=y.get("question", "unknown"), d=", ".join(y.get("d", [])) or "unknown",
                             feeds=", ".join(y.get("feeds", [])) or "unknown", jobs=", ".join(map(str, y.get("jobs", []))) or "unknown",
                             rows=0, matrices=0, commits="-", hosts="-", dates="unknown", device="-", backend="-", kinds="not in results/raw",
                             note=y.get("note", ""), files=0))

    def group(r):
        s = r["status"]
        return 0 if s == "current" else 1 if s.startswith("pilot") or s.startswith("smoke") else 2 if s.startswith("superseded") else 3
    titles = ["Current", "Pilot and smoke runs", "Superseded", "Status unknown"]
    out = ["# Experiment index", "",
           "Generated by `scripts/data/make_experiment_index.py` from `results/raw/**/*.meta.jsonl`, the CSV files themselves and the",
           "hand-written `results/experiments.yaml` (question, D-entry, figures / tables, status, extra Slurm ids). Do not edit by hand:",
           "edit the YAML and rerun. A field shown as `unknown` is not recorded anywhere we could find.", "",
           "Columns: *rows* counts benchmark rows (or Nsight Compute / torch / other CSV rows); *kinds* lists the file kinds found",
           "(bench = benchmark CSVs, ncu = Nsight Compute exports, torch = GCN results, other-csv = perf / STREAM / ablation tables, trace = per-warp timelines).",
           "Commit, host, Slurm job and date come from the sidecars (and the `ts` / `git_commit` columns); the raw data are not in git.", ""]
    for gi, t in enumerate(titles):
        sub = sorted((r for r in rows if group(r) == gi), key=lambda r: r["id"])
        if not sub:
            continue
        out += [f"## {t} ({len(sub)})", "",
                "| Experiment | Status | Question | D | Feeds | Kinds | Rows | Matrices | Commit(s) | Host(s) | Slurm job(s) | Dates | Device | Backend |",
                "|---|---|---|---|---|---|---:|---:|---|---|---|---|---|---|"]
        for r in sub:
            q = r["question"] + (f" *Note: {r['note']}*" if r["note"] else "")
            out.append("| " + " | ".join(cell(x) for x in (f"`{r['id']}`", r["status"], q, r["d"], r["feeds"], r["kinds"], f"{r['rows']:,}", r["matrices"],
                                                          r["commits"], r["hosts"], r["jobs"], r["dates"], r["device"], r["backend"])) + " |")
        out.append("")
    return "\n".join(out), warn


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=os.path.join(root, "results", "raw"))
    ap.add_argument("--yaml", default=os.path.join(root, "results", "experiments.yaml"))
    ap.add_argument("--out", default=os.path.join(root, "results", "EXPERIMENTS.md"))
    a = ap.parse_args()
    text, warn = build(a.raw, a.yaml)
    with open(a.out, "w") as f:
        f.write(text + "\n")
    for w in warn:
        print("warning:", w, file=sys.stderr)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
