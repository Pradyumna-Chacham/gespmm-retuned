#!/usr/bin/env python3
"""H3M (D-219): test the stated mechanism behind H3 ("the skew penalty is mostly a GPU effect").

Claim under test (explainer page 10): a CPU keeps most of its throughput on skewed rows because (a) one big core can take
a long row at full speed, and (b) an idle core costs a small share of the machine, while on the GPU (c) idle units waste a
large share and (d) lanes are lock-stepped with 31 neighbours. Pre-registered checks (D-219):
  P1 CPU 1 thread:   throughput at CoV 16 >= 0.90 of CoV 0 (geomean over d), at every N
  P2 CPU 16 threads: dynamic idle share (1 - 1/imbalance) at CoV 16 <= 0.10, and penalty(16 dyn) / penalty(1) >= 0.90
  P3 GPU row split:  SM idle share (1 - avg/max active cycles) at CoV 16 >= 0.25 and >= 2x its CoV 0 value; merge lower
  P4 GPU lanes:      threads per warp instruction (row split) falls >= 10% from CoV 0 to CoV 16 (reported, part (d))
Supported if P1, P2 and P3 hold at every N; part (d) is reported separately.

  python scripts/analysis/h3m_analysis.py [results/raw/H3M] [results/analysis_final/H3M]
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from ana import trace as T  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw/H3M"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/analysis_final/H3M"
ROW, MERGE = "crc_cf1_rpb4_v1_ldg1_sw0", "crc_cf2_rpb4_v1_ldg1_sw0_mp128"
GRID = re.compile(r"grid_d(\d+)_cov([\d.]+)$")


def gm(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def dc(m: str) -> tuple[int, float]:
    g = GRID.search(m)
    return int(g[1]), float(g[2])


def load(prefix: str) -> pd.DataFrame:
    fs = [f for f in glob.glob(os.path.join(RAW, f"{prefix}_grid_*.csv")) if not f.endswith(".bench.csv")]
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "status" in d:
        d = d[~d["status"].astype(str).str.contains("wrong|unsupported|error|fail", case=False)]
    d[["d", "c"]] = d["matrix"].apply(lambda m: pd.Series(dc(m)))
    return d


def penalty(d: pd.DataFrame, keys: list[str], val: str = "time_ms_med") -> pd.DataFrame:
    """throughput at CoV c / throughput at CoV 0 for the same d (same nnz) and keys; time-based (same flops)."""
    rows = []
    for k, g in d.groupby(keys + ["d"]):
        base = g[g["c"] == 0][val]
        if base.empty:
            continue
        for _, r in g.iterrows():
            rows.append({**dict(zip(keys + ["d"], k if isinstance(k, tuple) else (k,))), "c": r["c"],
                         "keep": float(base.iloc[0]) / float(r[val]), "imbalance": r.get("imbalance", np.nan)})
    return pd.DataFrame(rows)


def ncu_load() -> pd.DataFrame:
    out = []
    for f in glob.glob(os.path.join(RAW, "ncu_grid_*.csv")):
        if f.endswith(".bench.csv"):
            continue
        m = os.path.basename(f)[4:-4]
        df = pd.read_csv(f, low_memory=False)
        if "Kernel Name" not in df or len(df) < 2:
            continue
        df = df.iloc[1:].copy()
        x = df["Kernel Name"].astype(str).str.extract(r"^(?P<variant>[^@/]+)@(?P<N>\d+)/")
        df["variant"], df["N"] = x["variant"], pd.to_numeric(x["N"], errors="coerce")
        num = lambda s: pd.to_numeric(df[s].astype(str).str.replace(",", "", regex=False), errors="coerce")  # noqa: E731
        for c in ("gpu__time_duration.sum", "sm__cycles_active.max", "sm__cycles_active.avg",
                  "smsp__thread_inst_executed_per_inst_executed.ratio"):
            df[c] = num(c)
        for (v, n), g in df[df["variant"].notna()].groupby(["variant", "N"]):
            w = g["gpu__time_duration.sum"]
            out.append({"matrix": m, "variant": v, "N": int(n),
                        "sm_idle": 1.0 - g["sm__cycles_active.avg"].sum() / g["sm__cycles_active.max"].sum(),
                        "lanes": float((g["smsp__thread_inst_executed_per_inst_executed.ratio"] * w).sum() / w.sum())})
    d = pd.DataFrame(out)
    if not d.empty:
        d[["d", "c"]] = d["matrix"].apply(lambda m: pd.Series(dc(m)))
    return d


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    L = ["# H3M: CPU vs GPU skew penalty, mechanism test (D-219)", "",
         "keep = throughput at CoV c / throughput at CoV 0, same d (same nnz); geomean over d = 4..128.", ""]
    cpu, gpu, ncu = load("cpu"), load("gpu"), ncu_load()
    tp = os.path.join(RAW, "traces.csv")  # summarised in the job (h3m.sbatch); raw traces stay on the node
    tr = pd.read_csv(tp) if os.path.exists(tp) else pd.DataFrame()
    verdict = {}
    cells = []
    if not cpu.empty:
        cpu["series"] = cpu["variant"].astype(str) + "@" + cpu["threads"].astype(str) + "t"
        p = penalty(cpu, ["series", "N"])
        p["idle"] = 1 - 1 / p["imbalance"]
        cells.append(p.assign(side="cpu"))
        t = p.groupby(["N", "series", "c"]).agg(keep=("keep", gm), idle=("idle", "median")).reset_index()
        L += ["## CPU", "", t.pivot_table(index=["N", "c"], columns="series", values="keep").round(3).to_markdown(), "",
              "idle share (1 - 1/imbalance, median over d):", "",
              t.pivot_table(index=["N", "c"], columns="series", values="idle").round(3).to_markdown(), ""]
        k16 = t[t["c"] == 16]
        one = k16[k16["series"].str.endswith("@1t") & k16["series"].str.contains("dynamic")].set_index("N")["keep"]
        dyn = k16[k16["series"].str.contains("dynamic") & k16["series"].str.endswith("@16t")].set_index("N")
        verdict["P1"] = bool((one >= 0.90).all()) if len(one) else None
        verdict["P2"] = bool(((dyn["idle"] <= 0.10) & (dyn["keep"] / one.reindex(dyn.index) >= 0.90)).all()) if len(dyn) else None
    if not gpu.empty:
        gpu = gpu[gpu["timing_mode"].astype(str).eq("warm") | gpu["timing_mode"].isna()]
        p = penalty(gpu, ["variant", "N"])
        cells.append(p.assign(side="gpu", series=p["variant"]))
        t = p.groupby(["N", "variant", "c"])["keep"].apply(gm).reset_index()
        L += ["## GPU timing", "", t.pivot_table(index=["N", "c"], columns="variant", values="keep").round(3).to_markdown(), ""]
    if not ncu.empty:
        t = ncu.groupby(["N", "variant", "c"]).agg(sm_idle=("sm_idle", "median"), lanes=("lanes", "median")).reset_index()
        L += ["## GPU counters (median over d)", "", "SM idle share = 1 - avg/max SM active cycles:", "",
              t.pivot_table(index=["N", "c"], columns="variant", values="sm_idle").round(3).to_markdown(), "",
              "threads per warp instruction (32 = all lanes busy):", "",
              t.pivot_table(index=["N", "c"], columns="variant", values="lanes").round(2).to_markdown(), ""]
        r = t[t["variant"] == ROW].set_index(["N", "c"])
        mg = t[t["variant"] == MERGE].set_index(["N", "c"])
        ok3 = []
        for n in sorted(t["N"].unique()):
            try:
                hi, lo = r.loc[(n, 16.0), "sm_idle"], r.loc[(n, 0.0), "sm_idle"]
                ok3.append(hi >= 0.25 and hi >= 2 * lo and mg.loc[(n, 16.0), "sm_idle"] < hi)
            except KeyError:
                pass
        verdict["P3"] = bool(all(ok3)) if ok3 else None
        try:
            verdict["P4"] = bool(all(r.loc[(n, 16.0), "lanes"] <= 0.9 * r.loc[(n, 0.0), "lanes"] for n in sorted(t["N"].unique())))
        except KeyError:
            verdict["P4"] = None
    if not tr.empty:
        tr[["d", "c"]] = tr["matrix"].apply(lambda m: pd.Series(dc(m)))
        t = tr.groupby(["N", "variant", "c"])[["tail_share", "longest_warp_share", "mean_active_warps"]].median().reset_index()
        L += ["## GPU per-warp timelines (column block 0, median over d)", "",
              t.round(3).to_markdown(index=False), ""]
        tr.to_csv(os.path.join(OUT, "traces.csv"), index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_csv(os.path.join(OUT, "cells.csv"), index=False)
    if not ncu.empty:
        ncu.to_csv(os.path.join(OUT, "ncu.csv"), index=False)
    L += ["## Pre-registered checks (D-219)", ""] + [f"- {k}: {v}" for k, v in sorted(verdict.items())]
    sup = all(verdict.get(k) for k in ("P1", "P2", "P3"))
    L += ["", f"**Mechanism (a)-(c): {'supported' if sup else 'not supported'}**; lock-step part (d): {verdict.get('P4')}"]
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
