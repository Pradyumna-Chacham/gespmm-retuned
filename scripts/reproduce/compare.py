#!/usr/bin/env python
"""Compare a reproduction run with our measurements.

Usage:  python scripts/reproduce/compare.py RUN_DIR
Reads RUN_DIR/gpu_<matrix>.csv and RUN_DIR/cpu_<matrix>.csv, joins scripts/reproduce/expected.csv,
writes RUN_DIR/REPORT.md and prints it. Needs only pandas and numpy.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

PASS_LO, PASS_HI = 0.90, 1.10
CELL_LO, CELL_HI = 0.80, 1.25
LABEL = {
    "auto_vs_cusparse": "auto vs best cuSPARSE",
    "paper_vs_cusparse": "paper default (CF2, rpb 8) vs best cuSPARSE",
    "authors_vs_cusparse": "authors' kernel (legacy2) vs best cuSPARSE",
    "merge_vs_mkl": "merge vs MKL",
    "merge_vs_vendor_best": "merge vs best vendor library (MKL, AOCL)",
}


def ident(path):
    """First non-empty value of a log file, or empty."""
    try:
        with open(path) as f:
            return " ".join(f.read().split())
    except OSError:
        return ""


def fmt(x):
    return "n/a" if x != x else f"{x:.3f}"


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: compare.py RUN_DIR")
    run = sys.argv[1]
    mats = M.read_matrices(os.path.join(HERE, "matrices.txt"))
    exp = pd.read_csv(os.path.join(HERE, "expected.csv"))
    gpu = M.read_csvs(run, "gpu", mats)
    cpu = M.read_csvs(run, "cpu", mats)
    cells = pd.concat([M.gpu_cells(gpu), M.cpu_cells(cpu)], ignore_index=True)
    cells["N"] = cells["N"].astype(int)
    j = cells.merge(exp[["side", "matrix", "N", "metric", "value"]].rename(columns={"value": "ours"}),
                    on=["side", "matrix", "N", "metric"], how="left")
    j = j.rename(columns={"value": "measured"})
    j["ratio"] = j["measured"] / j["ours"]

    L = ["# Reproduction check report", ""]
    L.append(f"Run directory: `{run}`")
    for tag, name in (("gpu", "GPU"), ("cpu", "CPU")):
        s = ident(os.path.join(run, f"{tag}_node.txt"))
        L.append(f"- {name} node: {s if s else 'not recorded'}")
    L += ["",
          "Paper context: on the full 27 held-out matrices the paper reports auto at 1.18x cuSPARSE on the "
          "RTX 5060 Ti and merge at 1.07x the best vendor library on the EPYC 9115. This check uses a "
          "16-matrix subset, so compare against the 'ours' column below, not against those numbers.", "",
          f"Verdict rule: PASS if the overall geometric mean of measured/ours is within "
          f"{PASS_LO:.2f}-{PASS_HI:.2f}, otherwise CHECK (a different node or clock state can move "
          f"timings, so CHECK is not a failure).", ""]

    verdicts, outliers = [], []
    for metric in M.GPU_METRICS + M.CPU_METRICS:
        side = "gpu" if metric in M.GPU_METRICS else "cpu"
        L.append(f"## {metric}: {LABEL[metric]}")
        sub = j[j["metric"] == metric].dropna(subset=["ours"])
        if sub.empty:
            if metric == "merge_vs_vendor_best" and not cpu.empty and (cpu["variant"] == "aocl").sum() == 0:
                msg = "not measured (AOCL not built)"
            else:
                msg = "no measurements found"
            L += ["", msg, ""]
            verdicts.append((metric, msg))
            continue
        rows = []
        gm, go = M.geomean(sub["measured"]), M.geomean(sub["ours"])
        rows.append(["all", len(sub), fmt(gm), fmt(go), fmt(gm / go)])
        for n, g in sub.groupby("N"):
            a, b = M.geomean(g["measured"]), M.geomean(g["ours"])
            rows.append([int(n), len(g), fmt(a), fmt(b), fmt(a / b)])
        L += [""] + table(rows, ["N", "cells", "measured", "ours", "measured/ours"]) + [""]
        r = gm / go
        v = "PASS" if PASS_LO <= r <= PASS_HI else "CHECK"
        L += [f"Verdict: **{v}** (overall measured/ours = {r:.3f})", ""]
        verdicts.append((metric, f"{v} ({r:.3f})"))
        out = sub[(sub["ratio"] < CELL_LO) | (sub["ratio"] > CELL_HI)]
        for _, o in out.iterrows():
            outliers.append([metric, o["matrix"], int(o["N"]), fmt(o["measured"]), fmt(o["ours"]), fmt(o["ratio"])])

    L += ["## Summary", ""] + table([[m, v] for m, v in verdicts], ["metric", "verdict"]) + [""]
    L.append(f"## Cells outside measured/ours {CELL_LO:.2f}-{CELL_HI:.2f}")
    L.append("")
    if outliers:
        L += table(outliers, ["metric", "matrix", "N", "measured", "ours", "measured/ours"])
    else:
        L.append("None.")
    L.append("")
    missing = sorted(set(mats) - set(gpu["matrix"].unique() if not gpu.empty else []))
    if missing:
        L.append(f"GPU matrices with no usable rows: {', '.join(missing)}")
    missing = sorted(set(mats) - set(cpu["matrix"].unique() if not cpu.empty else []))
    if missing:
        L.append(f"CPU matrices with no usable rows: {', '.join(missing)}")

    text = "\n".join(L) + "\n"
    with open(os.path.join(run, "REPORT.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
