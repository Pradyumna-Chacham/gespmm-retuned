#!/usr/bin/env python3
"""Fit, evaluate and export the rulebook selector (docs/PHASE3_IMPLEMENTATION.md section 6).

  python scripts/analysis/train_rules.py [--exp-prefix X] [--model train|all] [--raw results/raw] [--datasets ...]
                                         [--merge-data 'glob'] [--out ...] [--header ...] [--cases ...]

1. Row-split rules (R2-R4): coordinate descent on the training matrices of the autotune sweep (X2, or Y2 of
   campaign nov2026 with --exp-prefix Y); --model all fits on all matrices instead.
2. R1 (merge or row split): coordinate descent on the merge cells (default: job 329227's archive; for nov2026
   pass the Y2 rows, --merge-data 'results/raw/Y2/gpu_*.csv').
3. Score held-out matrices against the kNN, the paper default and the best fixed config; leave-one-matrix-out.
4. Write
     include/rulebook_generated.hpp   (bench_gpu --variants rulebook and the PyTorch op)
     tests/rulebook_cases.inc         (Python's choices; test_rulebook checks the C++ matches)
     results/analysis/rulebook/       (report.md, params.json, held_out.csv, lomo.csv, merge_cells.csv, frequencies.csv)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import load, rules, selector, stats  # noqa: E402


def main() -> int:
    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(repo, "results", "raw"))
    ap.add_argument("--datasets", default=os.path.join(repo, "results", "datasets.csv"))
    ap.add_argument("--exp-prefix", default="", help="only experiments whose id starts with this (X: fb2026, Y: nov2026)")
    ap.add_argument("--model", choices=["all", "train"], default="train",
                    help="fit the row rules on the training split only (held-out numbers are honest; Y10 measures "
                         "them) or on all matrices (the deployed model; held-out numbers are then in-sample)")
    default_merge = os.path.join(repo, "results", "archive", "p3vf-329227", "*.csv")
    ap.add_argument("--merge-data", default=default_merge)
    ap.add_argument("--merge-split", action="store_true",
                    help="with --model train, fit R1 on the training matrices' merge cells only (nov2026's Y2 covers the test matrices)")
    ap.add_argument("--r1-row", choices=["best", "knn"], default="best",
                    help="row time R1 is fitted against: best measured row split, or the kNN's pick (leave-one-matrix-out)")
    ap.add_argument("--out", default=os.path.join(repo, "results", "analysis", "rulebook"))
    ap.add_argument("--header", default=os.path.join(repo, "include", "rulebook_generated.hpp"))
    ap.add_argument("--cases", default=os.path.join(repo, "tests", "rulebook_cases.inc"))
    a = ap.parse_args()

    df = load.load_bench(a.raw)
    if a.exp_prefix:
        df = df[df["exp"].str.startswith(a.exp_prefix)]
    df = load.main_rows(df)
    feats = load.load_features(a.datasets)
    ds = selector.build(df, feats)
    if ds.samples.empty:
        print("no autotune candidates found (need X2 rows)")
        return 1
    cells = rules.load_merge_cells(a.merge_data, a.datasets)
    if cells.empty:
        print("no merge cells found")
        return 1
    ev = rules.evaluate(ds, df, cells, a.model, a.merge_split, a.r1_row)
    p, h, mg = ev["params"], ev["held"], ev["merge"]
    gl_all, gl_tr = stats.geomean(ev["lomo"]["q_rulebook"]), stats.geomean(ev["lomo_train"]["q_rulebook"])

    exp2 = (a.exp_prefix or "X") + "2"
    probe = ("the merge probe" if a.merge_data == default_merge else f"merge cells from {a.merge_data}")
    n_fit, m_fit = ((ev["n_train"], len(ev["train"])) if a.model == "train" else (ev["n_train"] + ev["n_test"], len(ev["train"]) + len(ev["test"])))
    r1_desc = ("the best measured row split" if a.r1_row == "best"
               else f"the kNN's pick, leave-one-matrix-out")
    meta = {"generated": dt.date.today().isoformat(),
            "training data": f"{exp2} autotune sweep ({n_fit} samples from {m_fit} {'training' if a.model == 'train' else 'all'} matrices) and {probe} "
                             f"({mg['n_cells']} cells from {mg['n_matrices']} matrices)" + ("; provisional, refit on nov2026" if a.merge_data == default_merge else ""),
            "row part, geomean t_oracle/t_chosen": f"train {ev['q_train']:.3f}, held-out {ev['q_test']:.3f} ({ev['n_test']} samples from {len(ev['test'])} matrices), "
                                                   f"leave-one-matrix-out {gl_tr:.3f} (training matrices)",
            "R1 on the merge cells": f"{mg['rule']:.3f} (row only {mg['row_only']:.3f}, merge only {mg['merge_only']:.3f})"}
    if a.r1_row == "knn":
        meta["R1 row time"] = f"{r1_desc}; {ev['r1_dropped']} cells dropped"
    if a.model == "all":  # the deployed model has seen the test matrices: say so wherever the numbers appear
        meta["model"] = "fitted on ALL matrices (training + test): the held-out and train numbers below are in-sample; use --model train for honest ones"

    os.makedirs(os.path.dirname(os.path.abspath(a.header)), exist_ok=True)
    with open(a.header, "w") as f:
        f.write(rules.to_cpp(p, meta))
    with open(a.cases, "w") as f:
        f.write(rules.cases_cpp(p, ev["samples"], cells))

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump({k: (str(v) if v == rules.INF else v) for k, v in p.items()}, f, indent=1)
    h.to_csv(os.path.join(a.out, "held_out.csv"), index=False)
    ev["lomo"].to_csv(os.path.join(a.out, "lomo.csv"), index=False)
    ev["freq"].to_csv(os.path.join(a.out, "frequencies.csv"), index=False)
    cm = ev["cells"].copy()
    dec = [rules.choose(p, d, c, k, int(n))["decomp"] for d, c, k, n in zip(cm["mean_deg"], cm["cov"], cm["K"], cm["N"])]
    cm["rule_decomp"] = dec
    cm["q_rule"] = rules.merge_q(cm, p["beta"], p["nu"])
    cm.to_csv(os.path.join(a.out, "merge_cells.csv"), index=False)

    lines = ["# Rulebook selector report", ""] + [f"- **{k}:** {v}" for k, v in meta.items()]
    lines += ["", "## Fitted parameters", "", "| parameter | value | meaning |", "|---|---|---|"]
    lines += [f"| {k} | {p[k]:g} | {rules.PARAM_DOC[k]} |" for k in p]
    lines += ["", f"Unmeasured choices (charged q = {rules.MISS_Q}): {ev['miss_train']} on the training samples, {ev['miss_test']} on the held-out samples.",
              "", "## Row part on held-out matrices" + (" (in-sample: --model all)" if a.model == "all" else ""), "", f"Test matrices: {', '.join(ev['test'])}", "",
              "| policy | geomean t_oracle / t_chosen [95% CI] | worst |", "|---|---|---|"]
    for k, label in (("rulebook", "rulebook (row-split rules R2-R4)"), ("knn", "deployed kNN (3-NN over a 6-config portfolio)"),
                     ("paper", "paper default (CF 2, RPB 8, VEC 1)"), ("fixed", f"best single config on train {ev['fixed']}")):
        g, lo, hi = stats.geomean_ci(h[f"q_{k}"])
        lines.append(f"| {label} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {h[f'q_{k}'].min():.3f} |")
    gk = stats.geomean(h["q_knn"])
    gr = stats.geomean(h["q_rulebook"])
    lines += [f"| perfect choice within the kNN portfolio (ceiling) | {ev['ceiling']:.3f} | |", "",
              f"The rulebook is {gk - gr:.3f} below the kNN on held-out matrices (target: within 0.03 and >= 0.90 absolute).", "",
              "## Leave-one-matrix-out (refit per fold)", "",
              f"- Over the {len(ev['train'])} training matrices: geomean {gl_tr:.3f}, worst {ev['lomo_train']['q_rulebook'].min():.3f}.",
              f"- Over all {ev['lomo']['matrix'].nunique()} matrices: geomean {gl_all:.3f}, worst {ev['lomo']['q_rulebook'].min():.3f}.",
              "", "## R1 on the merge cells", "",
              f"{mg['n_cells']} cells (matrix, N) from {mg['n_matrices']} matrices; q = min(row, merge) / chosen, with {r1_desc} as the row time" + (f"; {ev['r1_dropped']} cells without a kNN time dropped." if a.r1_row == "knn" else "."), "",
              "| policy | geomean q |", "|---|---|", f"| row split only | {mg['row_only']:.3f} |", f"| merge path only | {mg['merge_only']:.3f} |",
              f"| rule (beta {p['beta']:g}, nu {p['nu']:g}) | {mg['rule']:.3f} |", f"| rule, leave-one-matrix-out | {mg['lomo']:.3f} |",
              "", "## Rule frequencies (all X2 samples unless noted)", "", "| rule | share |", "|---|---|"]
    lines += [f"| {r.rule} | {r.share:.3f} |" for r in ev["freq"].itertuples()]
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
