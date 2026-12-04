#!/usr/bin/env python3
"""XC (D-221, test C): CPU bf16 GCN training against fp32, with the O5 loss bar.

Claim under test (explainer page 10): "we did not test training accuracy on the CPU". The CPU +bf16 kernels round B only,
accumulate in fp32 and write fp32 C; the GPU bf16 GCN (D-197, O5g) kept H, the SpMM output and the backward in bf16 and
failed the bar on cora / citeseer / pubmed. torch_ext/cpu_bf16_gcn.py trains the same GCN on the CPU in four modes.

The bar is o5_analysis.py's: drift = max over seeds |mode - f32| / f32 at the last epoch, per (graph, hidden); accept if
drift <= threshold = max(GPU drift_f32, 1e-3), GPU drift_f32 = max over seeds |torch_sparse - ours_auto| / ours_auto of the
fp32 O5g curves (results/raw/O5g/loss_f32.csv). Also reported: the CPU's own fp32 spread (f32_coo vs f32) and the first
epoch at which each curve departs from f32 by more than the threshold (max over seeds, relative, per epoch).
Pre-registered verdicts (D-221):
  C1  cpu_bf16 passes the bar on every (graph, hidden)
  C2  gpu_style_bf16 fails the bar on at least one of the (graph, hidden) rows where the GPU bf16 run (O5g) failed;
      if C2 is False the emulation is not faithful and C1 is weaker evidence.

  python scripts/analysis/xc_analysis.py [results/raw/XC] [results/analysis_final/XC] [results/raw/O5g]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results", "raw", "XC")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "results", "analysis_final", "XC")
O5G = sys.argv[3] if len(sys.argv) > 3 else os.path.join(REPO, "results", "raw", "O5g")
FLOOR = 1e-3
KEYS = ["graph", "hidden"]


def read_gpu(prec: str) -> pd.DataFrame:
    p = os.path.join(O5G, f"loss_{prec}.csv")
    if not (os.path.exists(p) and os.path.getsize(p) > 0):
        return pd.DataFrame()
    x = pd.read_csv(p)
    if "seed" not in x.columns:
        x["seed"] = 0
    return x


def last(x: pd.DataFrame, col: str, val: str) -> pd.Series:
    x = x[x[col] == val].sort_values("epoch")
    return x.groupby(KEYS + ["seed"]).loss.last()


def drift(a: pd.Series, ref: pd.Series) -> pd.Series:
    """max over seeds of |a - ref| / |ref|, per (graph, hidden)."""
    j = pd.concat([a.rename("a"), ref.rename("r")], axis=1, join="inner")
    return (abs(j.a - j.r) / abs(j.r)).groupby(level=KEYS).max()


def departure(c: pd.DataFrame, mode: str, thr: pd.Series) -> dict:
    """First epoch at which max over seeds of |mode - f32| / f32 exceeds the threshold, per (graph, hidden); None = never."""
    p = c.pivot_table(index=KEYS + ["seed", "epoch"], columns="mode", values="loss")
    if mode not in p.columns or "f32" not in p.columns:
        return {}
    rel = (abs(p[mode] - p["f32"]) / abs(p["f32"])).groupby(level=KEYS + ["epoch"]).max()
    out = {}
    for k, t in thr.items():
        if k not in rel.index.droplevel("epoch"):
            continue
        r = rel.xs(k, level=KEYS)
        bad = r[r > t]
        out[k] = int(bad.index.min()) if len(bad) else None
    return out


def verdict(v) -> str:
    return "None" if v is None else str(bool(v))


def main() -> None:
    p = os.path.join(RAW, "loss.csv")
    if not os.path.exists(p):
        sys.exit(f"no {p}")
    c = pd.read_csv(p)
    os.makedirs(OUT, exist_ok=True)
    ref = last(c, "mode", "f32")

    # GPU spread of two fp32 implementations (as o5_analysis.py) and the GPU bf16 drift against ours f32
    thr_gpu, gpu_bf16 = pd.Series(dtype=float), pd.Series(dtype=float)
    g32 = read_gpu("f32")
    note = ""
    if not g32.empty:
        ours32, torch32 = last(g32, "backend", "ours_auto"), last(g32, "backend", "torch_sparse")
        thr_gpu = drift(torch32, ours32)
        gb = read_gpu("bf16")
        if not gb.empty:
            gpu_bf16 = drift(last(gb, "backend", "ours_auto"), ours32)
    else:
        note = f"no fp32 GPU loss curves in {O5G}: threshold is the floor {FLOOR:g} for every row, and C2 cannot be decided."

    rows = []
    for mode in ("f32_coo", "cpu_bf16", "gpu_style_bf16"):
        if mode not in set(c["mode"]):
            continue
        d = drift(last(c, "mode", mode), ref)
        for k, v in d.items():
            gd = float(thr_gpu.get(k, np.nan))
            thr = max(gd, FLOOR) if gd == gd else FLOOR
            seeds = len(ref.xs(k, level=KEYS)) if k in ref.index.droplevel("seed") else 0
            rows.append({"graph": k[0], "hidden": k[1], "mode": mode, "seeds": seeds, "drift": v, "gpu_drift_f32": gd,
                         "threshold": thr, "accept": bool(v <= thr), "gpu_bf16_drift": float(gpu_bf16.get(k, np.nan))})
    if not rows:
        sys.exit("no non-reference modes in loss.csv")
    t = pd.DataFrame(rows)
    for mode in t["mode"].unique():
        thr = t[t["mode"] == mode].set_index(KEYS).threshold
        dep = departure(c, mode, thr)
        t.loc[t["mode"] == mode, "first_departure_epoch"] = [dep.get((g, h)) for g, h in zip(t[t["mode"] == mode].graph, t[t["mode"] == mode].hidden)]
    t.to_csv(os.path.join(OUT, "drift.csv"), index=False)

    def fmt(x) -> str:
        return "n/a" if x != x else f"{x:.3g}"

    L = ["# XC: CPU bf16 GCN training (D-221, test C)", "",
         "Drift = max over seeds |mode - f32| / f32 at the last epoch, per (graph, hidden). Threshold = max(GPU drift_f32 "
         f"(O5g, torch_sparse vs ours_auto, fp32), {FLOOR:g}). Departure = first epoch at which the per-epoch relative "
         "difference to f32 (max over seeds) exceeds the threshold.", ""]
    if note:
        L += [note, ""]
    for mode, what in (("f32_coo", "CPU fp32 spread (CSR vs COO SpMM)"), ("cpu_bf16", "CPU bf16 (B rounded to bf16, fp32 accumulate)"),
                       ("gpu_style_bf16", "GPU-style bf16 emulation (H, SpMM output and backward in bf16)")):
        x = t[t["mode"] == mode]
        if x.empty:
            continue
        L += [f"## {what}: `{mode}`", "", "| graph | hidden | seeds | drift | threshold | GPU drift_f32 | GPU bf16 drift | departs at epoch | accept |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in x.iterrows():
            dep = r.first_departure_epoch
            L.append(f"| {r.graph} | {r.hidden} | {r.seeds} | {fmt(r.drift)} | {fmt(r.threshold)} | {fmt(r.gpu_drift_f32)} | "
                     f"{fmt(r.gpu_bf16_drift)} | {'never' if dep != dep or dep is None else int(dep)} | {'yes' if r.accept else 'no'} |")
        L.append("")

    # verdicts
    cb = t[t["mode"] == "cpu_bf16"]
    c1 = bool(cb.accept.all()) if len(cb) else None
    gs = t[t["mode"] == "gpu_style_bf16"]
    failed_gpu = {k for k, v in gpu_bf16.items() if v > max(float(thr_gpu.get(k, np.nan)), FLOOR)} if len(gpu_bf16) else set()
    if len(gs) and failed_gpu:
        fails = {(r.graph, r.hidden) for _, r in gs.iterrows() if not r.accept}
        c2 = bool(fails & failed_gpu)
    else:
        c2 = None
    L += ["## Verdicts (pre-registered, D-221)", "",
          f"- GPU bf16 rows that failed the bar (O5g, D-197): {sorted(failed_gpu) if failed_gpu else 'none or O5g missing'}",
          f"- C1 (CPU bf16 trains as well as fp32, cpu_bf16 passes on every (graph, hidden)): {verdict(c1)}",
          f"- C2 (emulation faithful, gpu_style_bf16 fails on at least one GPU-failed row): {verdict(c2)}"]
    if c2 is False:
        L.append("- C2 is False: the emulation does not reproduce the GPU failure, so C1 is weaker evidence.")
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nC1: {verdict(c1)}\nC2: {verdict(c2)}")
    print(f"wrote {OUT}/SUMMARY.md, drift.csv")


if __name__ == "__main__":
    main()
