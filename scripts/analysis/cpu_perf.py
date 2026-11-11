#!/usr/bin/env python3
"""B1 CPU profiling analysis (docs/PHASE3_IMPLEMENTATION.md 5.1).

  .venv/bin/python scripts/analysis/cpu_perf.py [--raw results/raw/B1] [--out results/analysis/cpu_perf]

Reads <raw>/perf.csv (matrix,N,variant,iters,nnz,event,count,enabled_pct; from cpu_perf.sbatch) and the
timing CSVs <raw>/cpu_*.csv. Writes <out>/counters.csv and <out>/report.md. Either input may be missing.
Per (matrix, N, variant): delta = (count at K=Kc - count at K=0) / Kc, i.e. the counts of one multiply.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd

EVENTS = ["cycles", "instructions", "L1-dcache-loads", "L1-dcache-load-misses", "LLC-loads",
          "LLC-load-misses", "branch-misses"]
# Interpretation rules (spec 5.1), applied against MKL on the same (matrix, N):
INSTR_RATIO = 1.5       # instructions per nonzero-column above this x MKL -> code generation
LLC_RATIO = 1.25        # LLC misses per nonzero above this x MKL -> B access locality
IPC_LOW = 1.5           # IPC below this ...
L1_MISS_LOW = 0.10      # ... with an L1 miss rate below this, and LLC misses per nonzero below ...
LLC_MPN_LOW = 0.02      # ... this (per nonzero-column) -> latency chain
BASES = {"omp:dynamic:64+pf8": "omp:dynamic:64", "merge:4": "merge", "merge:16": "merge"}


def pk_base(label: str) -> str | None:
    """The base label of a `+pk<R>` label (the label with the +pk suffix removed), else None."""
    m = re.search(r"\+pk\d+", label)
    return label[:m.start()] + label[m.end():] if m else None


def load_counters(raw: str) -> pd.DataFrame:
    path = os.path.join(raw, "perf.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    d = pd.read_csv(path)
    d["event"] = d["event"].astype(str).str.replace(r":[a-zA-Z]+$", "", regex=True)
    d["count"] = pd.to_numeric(d["count"], errors="coerce")
    keys = ["matrix", "N", "variant"]
    rows = []
    for key, g in d.groupby(keys):
        ks = sorted(g["iters"].unique())
        if len(ks) < 2 or ks[0] != 0:
            continue  # need K=0 and K=Kc
        kc = ks[-1]
        c0 = g[g["iters"] == 0].drop_duplicates("event", keep="last").set_index("event")["count"]
        c1 = g[g["iters"] == kc].drop_duplicates("event", keep="last").set_index("event")["count"]
        pct = g[g["iters"] == kc].drop_duplicates("event", keep="last").set_index("event")["enabled_pct"]
        r = dict(zip(keys, key))
        r.update(nnz=int(g["nnz"].iloc[0]), Kc=int(kc), M=np.nan)
        for e in EVENTS:
            r[e] = (c1.get(e, np.nan) - c0.get(e, np.nan)) / kc
        r["min_enabled_pct"] = pd.to_numeric(pct, errors="coerce").min()
        rows.append(r)
    if not rows:
        return pd.DataFrame()
    c = pd.DataFrame(rows).drop(columns="M")
    nn = c["nnz"] * c["N"]
    c["ipc"] = c["instructions"] / c["cycles"]
    c["instr_per_nnzcol"] = c["instructions"] / nn
    c["l1_miss_rate"] = c["L1-dcache-load-misses"] / c["L1-dcache-loads"]
    c["llc_miss_rate"] = c["LLC-load-misses"] / c["LLC-loads"]
    c["l1_miss_per_nnzcol"] = c["L1-dcache-load-misses"] / nn
    c["llc_miss_per_nnzcol"] = c["LLC-load-misses"] / nn
    # branch misses per row: rows are not in perf.csv; per nonzero is the stable proxy when M is unknown
    c["branch_miss_per_nnz"] = c["branch-misses"] / c["nnz"]
    c["branch_miss_per_row"] = np.nan  # filled from the timing CSVs below when M is known
    mk = c[c["variant"] == "mkl"].set_index(["matrix", "N"])
    for col in ["cycles", "instructions", "ipc", "instr_per_nnzcol", "l1_miss_rate", "llc_miss_rate",
                "l1_miss_per_nnzcol", "llc_miss_per_nnzcol", "branch-misses"]:
        ref = c.set_index(["matrix", "N"]).index.map(lambda k: mk[col].get(k, np.nan) if k in mk.index else np.nan)
        c[col + "_vs_mkl"] = c[col].to_numpy() / np.asarray(ref, dtype=float)
    return c.sort_values(["matrix", "N", "variant"]).reset_index(drop=True)


def load_timings(raw: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(raw, "cpu_*.csv")))]
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    if "status" in t:
        t = t[t["status"] == "ok"]
    col = "variant" if "variant" in t.columns else None
    if col is None:
        return pd.DataFrame()
    return t[["matrix", "M", "N", "variant", "time_ms_med"]].rename(columns={"time_ms_med": "ms"})


def geomean(x) -> float:
    x = np.asarray([v for v in x if v and v > 0 and not math.isnan(v)], dtype=float)
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def verdicts(c: pd.DataFrame) -> list[tuple[str, int, str, str]]:
    out = []
    for _, r in c.iterrows():
        v = []
        if r["variant"] != "mkl":
            a, b = r.get("instr_per_nnzcol_vs_mkl"), r.get("llc_miss_per_nnzcol_vs_mkl")
            if a == a and a > INSTR_RATIO:
                v.append(f"code generation ({a:.2f}x MKL instructions per nonzero-column; check objdump of row_tile<16>)")
            if b == b and b > LLC_RATIO:
                v.append(f"B access locality ({b:.2f}x MKL LLC misses per nonzero-column)")
        if (r["ipc"] == r["ipc"] and r["ipc"] < IPC_LOW and r["l1_miss_rate"] < L1_MISS_LOW
                and r["llc_miss_per_nnzcol"] < LLC_MPN_LOW):
            v.append(f"latency chain (IPC {r['ipc']:.2f} with few misses)")
        out.append((r["matrix"], int(r["N"]), r["variant"], "; ".join(v) if v else "none of the three rules fires"))
    return out


def md(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    if df.empty:
        return "(no data)\n"
    cols = [str(x) for x in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for x in r:
            cells.append(floatfmt.format(x) if isinstance(x, (float, np.floating)) and x == x
                         else ("" if isinstance(x, float) else str(x)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(repo, "results", "raw", "B1"))
    ap.add_argument("--out", default=os.path.join(repo, "results", "analysis", "cpu_perf"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c, t = load_counters(a.raw), load_timings(a.raw)
    rep = ["# B1 CPU profiling\n", f"Inputs: `{a.raw}` (perf.csv, cpu_*.csv).\n"]

    if c.empty:
        rep.append("\nNo usable counters (perf.csv missing or without a K=0 and a K=Kc run per variant).\n")
    else:
        if not t.empty:
            mrows = t.drop_duplicates("matrix").set_index("matrix")["M"]
            c["branch_miss_per_row"] = c["branch-misses"] / c["matrix"].map(mrows)
        c.to_csv(os.path.join(a.out, "counters.csv"), index=False)
        miss = [e for e in EVENTS if c[e].isna().all()]
        if miss:
            rep.append(f"\nEvents with no count (unsupported on this node): {', '.join(miss)}.\n")
        low = c[c["min_enabled_pct"] < 95]
        if len(low):
            rep.append(f"\nWarning: {len(low)} rows had an event enabled <95% of the time (multiplexing).\n")
        show = ["matrix", "N", "variant", "ipc", "instr_per_nnzcol", "l1_miss_rate", "llc_miss_rate",
                "l1_miss_per_nnzcol", "llc_miss_per_nnzcol", "branch_miss_per_row"]
        rep.append("\n## Counters per multiply (delta of K=Kc minus K=0, divided by Kc)\n\n" + md(c[show]))
        vs = ["matrix", "N", "variant"] + [x for x in c.columns if x.endswith("_vs_mkl")]
        if c["variant"].eq("mkl").any():
            rep.append("\n## Each variant divided by MKL (same matrix, N)\n\n" + md(c[vs]))
        else:
            rep.append("\n## Each variant divided by MKL\n\nNo `mkl` rows (MKL not available in this run).\n")
        rep.append(f"\n## Interpretation\n\nRules (vs MKL on the same matrix and N): instructions per nonzero-column "
                   f"> {INSTR_RATIO}x -> code generation; LLC misses per nonzero-column > {LLC_RATIO}x -> B access "
                   f"locality; IPC < {IPC_LOW} with L1 miss rate < {L1_MISS_LOW} and LLC misses per nonzero-column "
                   f"< {LLC_MPN_LOW} -> latency chain. Thresholds are constants at the top of cpu_perf.py.\n\n")
        for m, n, v, s in verdicts(c):
            rep.append(f"- {m}, N={n}, {v}: {s}\n")

    if t.empty:
        rep.append("\n## Timings\n\nNo timing CSVs (cpu_*.csv).\n")
    else:
        g = t.groupby(["variant", "N"])["ms"].agg(geomean).unstack("N")
        g.insert(0, "variant", g.index)
        rep.append("\n## Geomean time (ms) over matrices, per N\n\n" + md(g.reset_index(drop=True)))
        rows = []
        pairs = dict(BASES)
        for v in g.index:  # B2b: every +pk<R> label against its base (the same label without +pk<R>)
            if pk_base(v):
                pairs[v] = pk_base(v)
        for ab, base in pairs.items():
            if ab in g.index and base in g.index:
                r = (g.loc[ab].drop("variant").astype(float) / g.loc[base].drop("variant").astype(float))
                rows.append({"ablation": f"{ab} / {base}", **{int(k): v for k, v in r.items()}})
        if "mkl" in g.index:
            for v in g.index:
                if v != "mkl":
                    r = g.loc[v].drop("variant").astype(float) / g.loc["mkl"].drop("variant").astype(float)
                    rows.append({"ablation": f"{v} / mkl", **{int(k): x for k, x in r.items()}})
        rep.append("\n## Ratios of geomean times (below 1 = the numerator is faster)\n\n" + md(pd.DataFrame(rows)))
        pk = [v for v in g.index if pk_base(v) and pk_base(v) in g.index]
        if pk:  # keep rule (PHASE3_IMPLEMENTATION.md 5.2b): faster on all matrices at the N, or >= 5% faster
            #  in geomean with no matrix more than 2% slower
            pm = t.pivot_table(index=["variant", "matrix"], columns="N", values="ms")
            keep = []
            for v in pk:
                for n in pm.columns:
                    if n not in (16, 32):
                        continue
                    num, den = pm.loc[v][n], pm.loc[pk_base(v)][n]
                    r = (num / den).dropna()
                    if r.empty:
                        continue
                    gm = float(np.exp(np.log(r).mean()))
                    keep.append({"variant": v, "N": int(n), "matrices": len(r), "geomean ratio": gm,
                                 "worst ratio": float(r.max()), "faster on all": bool((r < 1).all()),
                                 "keep rule": bool((r < 1).all() or (gm <= 0.95 and r.max() <= 1.02))})
            rep.append("\n## Keep rule for `+pk<R>` (N = 16, 32; ratio = variant / base time per matrix)\n\n"
                       + md(pd.DataFrame(keep)))
        per = t.pivot_table(index=["matrix", "variant"], columns="N", values="ms")
        rep.append("\n## Per-matrix times (ms)\n\n" + md(per.reset_index()))
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("".join(rep))
    print(f"wrote {a.out}/report.md" + ("" if c.empty else " and counters.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
