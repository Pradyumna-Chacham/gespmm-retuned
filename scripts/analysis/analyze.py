#!/usr/bin/env python3
"""Run the whole analysis: load every benchmark / profiler CSV, derive per-(matrix, N) tables,
draw every figure and table, and write results/analysis/SUMMARY.md with one finding per item.

  python scripts/analysis/analyze.py [--raw results/raw] [--datasets results/datasets.csv]
                                     [--out results/analysis] [--exp-prefix pilot_] [--exps FS,H1,fin_F25]
Missing inputs never stop the run: that item is listed as skipped with the reason.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import traceback

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import derive, figures as F, load, ncu  # noqa: E402
from ana.plots import FigureWriter, to_markdown  # noqa: E402


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(repo, "results", "raw"))
    ap.add_argument("--datasets", default=os.path.join(repo, "results", "datasets.csv"))
    ap.add_argument("--out", default=os.path.join(repo, "results", "analysis"))
    ap.add_argument("--exp-prefix", default="", help="only experiments whose id starts with this (e.g. pilot_)")
    ap.add_argument("--exps", default="", help="comma list: only these experiment ids (the final campaign mixes "
                                               "fin_* with FS / H1 rows, which a prefix can't select)")
    ap.add_argument("--device", default=load.MAIN_DEVICE, help="GPU name substring for every main-GPU item")
    ap.add_argument("--data", default=os.environ.get("GESPMM_DATA", os.path.expanduser("~/gespmm-data")),
                    help="matrix files (.csrbin) for the analytical traffic model")
    a = ap.parse_args()

    exps = set(filter(None, a.exps.split(",")))

    def keep(ids: pd.Series) -> pd.Series:
        ids = ids.astype(str)
        return ids.str.startswith(a.exp_prefix) & (ids.isin(exps) if exps else True)

    df_all = load.load_bench(a.raw)
    if a.exp_prefix or exps:
        df_all = df_all[keep(df_all["exp"])]
    df = load.main_rows(df_all, a.device)  # X13 (other GPUs) and X14 (relabelings) have their own items
    feats = load.load_features(a.datasets)
    df = load.attach_features(df, feats)
    fw = FigureWriter(a.out)

    gt = derive.gpu_table(df)
    if not gt.empty:
        gt = gt.join(feats[["mean_deg", "cov", "tile_fill", "gini", "family"]], on="matrix")
    ct = derive.cpu_table(df)
    pg = derive.pooled(df, "gpu", "warm")
    nc = load.load_ncu(a.raw)  # schema-checked; Parquet when results/parquet exists (E1 / E3)
    if not nc.empty:
        if a.exp_prefix or exps:
            nc = nc[keep(nc["exp"])]
        nc = nc.join(feats[["nnz"]], on="matrix")
    tg = load.load_torch(a.raw)
    if (a.exp_prefix or exps) and not tg.empty and "exp_id" in tg:
        tg = tg[keep(tg["exp_id"])]
    mx = load.load_maxagg(a.raw)
    if (a.exp_prefix or exps) and not mx.empty and "exp_id" in mx:
        mx = mx[keep(mx["exp_id"])]
    gt.to_csv(os.path.join(a.out, "tables", "gpu_per_matrix_N.csv"), index=False)
    ct.to_csv(os.path.join(a.out, "tables", "cpu_per_matrix_N.csv"), index=False)

    jobs = [
        ("reproduction", lambda: F.t1_speedups(gt, fw)), ("reproduction", lambda: F.f1_gflops(gt, feats, fw)),
        ("reproduction", lambda: F.f3_best_cf(gt, fw)), ("reproduction", lambda: F.f4_legacy_vs_ours(pg, fw)),
        ("reproduction", lambda: F.t2_ncu(nc, fw)),
        ("hypotheses", lambda: F.f5_h1(gt, fw)), ("hypotheses", lambda: F.f6_h2(gt, fw, feats)),
        ("hypotheses", lambda: F.f7_h3(gt, ct, fw)), ("hypotheses", lambda: F.f8_h4(gt, ct, fw)),
        ("hypotheses", lambda: F.f30_decomp(gt, feats, fw)), ("hypotheses", lambda: F.f31_crossover(gt, fw)),
        ("hypotheses", lambda: F.f33_h3_matched(gt, ct, fw)),
        ("tuning and ablations", lambda: F.f11_tuning(gt, fw)), ("tuning and ablations", lambda: F.f13_selector(df, feats, fw, a.raw, gt)), ("tuning and ablations", lambda: F.t9_cf_rule(gt, fw)), ("tuning and ablations", lambda: F.f12_ablations(pg, gt, fw)),
        ("tuning and ablations", lambda: F.t8_option_value(pg, fw)),
        ("scaling", lambda: F.f9_cpu_scaling(df, fw)), ("scaling", lambda: F.f10_size(gt, ct, feats, fw)),
        ("scaling", lambda: F.f28_sm_scaling(df, gt, fw)),
        ("timing modes, energy, resources", lambda: F.f18_l2_cliff(df, gt, feats, fw)),
        ("timing modes, energy, resources", lambda: F.f19_launch(df, fw)),
        ("timing modes, energy, resources", lambda: F.f20_energy(df, gt, fw)),
        ("timing modes, energy, resources", lambda: F.t6_resources(df, gt, fw)),
        ("tuning and ablations", lambda: F.f22_breakeven(pg, gt, fw)),
        ("tuning and ablations", lambda: F.f26_subwarp(gt, fw)),
        ("cross-generation", lambda: F.f21_crossgen(load.attach_features(df_all, feats), fw)),
        ("locality", lambda: F.f25_locality(load.attach_features(load.on_device(df_all, a.device), feats), feats, fw)),
        ("precision", lambda: F.f27_fp16(load.on_device(df_all, a.device), fw)),
        ("CPU variants", lambda: F.t3_cpu(ct, fw)),
        ("end to end (PyTorch)", lambda: F.t5_gcn(tg, fw)),
        ("end to end (PyTorch)", lambda: F.f29_maxagg(mx, fw)),
        ("profiling", lambda: F.f23_model(nc, a.data, fw)),
        ("profiling", lambda: F.f24_timelines(a.raw, feats, fw)),
        ("profiling", lambda: F.f24b_merge_timelines(a.raw, feats, fw)),
        ("profiling", lambda: F.f14_roofline(nc, fw, F.measured_gpu_roof(a.raw))), ("profiling", lambda: F.f15_stalls(nc, fw)),
        ("measurement quality", lambda: F.f17_noise(df, fw)),
    ]
    results = []
    for section, job in jobs:
        try:
            results.append((section, job()))
        except Exception as e:  # keep going: a broken item must not hide the others
            fid = getattr(job, "__name__", "?")
            results.append((section, F.Finding(fid, "failed", skipped=f"{type(e).__name__}: {e}")))
            traceback.print_exc()

    fw.macro("rowsTotal", str(len(df)))
    fw.macro("matricesTotal", str(df["matrix"].nunique()))
    fw.write_macros()
    write_summary(a.out, df, gt, ct, nc, results)
    print(f"analysis written to {a.out}: {sum(1 for _, r in results if not r.skipped)} items, "
          f"{sum(1 for _, r in results if r.skipped)} skipped")
    return 0


def write_summary(out, df, gt, ct, nc, results):
    L = [f"# Analysis summary", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `scripts/analysis/analyze.py`.", ""]
    L += ["## Data coverage", "", "| experiment | backend | rows | timed and valid | matrices | not ok (status) |", "|---|---|---|---|---|---|"]
    for (e, b), g in df.groupby(["exp", "backend"]):
        bad = int(((g["status"] != "ok") | (g["correct"] == 0)).sum())  # oom / unsupported / wrong; trace runs (X16) are ok but untimed
        L.append(f"| {e} | {b} | {len(g)} | {int(g['valid'].sum())} | {g['matrix'].nunique()} | {bad} |")
    L += ["", f"Profiled (Nsight Compute): {0 if nc.empty else nc['matrix'].nunique()} matrices, {0 if nc.empty else len(nc)} variant calls.", ""]
    wrong = df[df["correct"] == 0]
    L += [f"Wrong results: **{len(wrong)}**" + ("" if wrong.empty else " — " + ", ".join(sorted(set(wrong['matrix'] + ':' + wrong['variant'])))[:500]), ""]
    L += ["## Provenance", ""]
    for col, label in (("git_commit", "commits"), ("run_id", "run ids"), ("device", "devices"), ("host", "hosts")):
        if col in df:
            vals = df[col].dropna().astype(str).value_counts()
            L.append(f"- **{label}:** " + ", ".join(f"`{k}` ({v})" for k, v in vals.head(12).items()))
    dirty = df["git_commit"].astype(str).str.endswith("-dirty").sum() if "git_commit" in df else 0
    if dirty:
        L.append(f"- ⚠ {dirty} rows come from uncommitted code (`-dirty`); final runs must use a clean, tagged build.")
    L.append("")
    section = None
    for sec, r in results:
        if sec != section:
            L += [f"## {sec[0].upper() + sec[1:]}", ""]
            section = sec
        if r.skipped:
            L.append(f"- **{r.id} · {r.title}** — _skipped: {r.skipped}_")
        else:
            L.append(f"- **{r.id} · {r.title}{'' if r.title.endswith('?') else '.'}** {r.text} " + " ".join(f"[{os.path.basename(p)}]({p})" for p in r.files))
            if r.id in ("T1", "T9") and hasattr(r, "table"):
                L += ["", to_markdown(r.table), ""]
    later = os.path.join(out, "LATER_RUNS.md")  # hand-written context from runs after this campaign
    if os.path.exists(later):
        with open(later) as f:
            L += ["", f.read().rstrip()]
    with open(os.path.join(out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
