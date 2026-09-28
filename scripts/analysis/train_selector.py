#!/usr/bin/env python3
"""Train, evaluate and export the kernel-configuration selector (phase 2 of the campaign).

  python scripts/analysis/train_selector.py [--exp-prefix X] [--raw results/raw] [--datasets ...]

1. Build (matrix, N) samples from the autotune sweep (X2).
2. Choose the tree depth by leave-one-matrix-out CV on the training matrices only.
3. Score on held-out matrices and by leave-one-matrix-out CV over all matrices.
4. Fit the deployed tree on ALL matrices with that depth and write
     include/selector_generated.hpp   (used by bench_gpu --variants selector and the PyTorch op)
     tests/selector_cases.inc         (Python's predictions; test_selector checks the C++ tree matches)
     results/analysis/selector/       (report.md, held_out.csv, lomo.csv, tree.txt)
Then rebuild (scripts/arc/build.sh) before running X10.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import load, selector, stats  # noqa: E402


def main() -> int:
    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(repo, "results", "raw"))
    ap.add_argument("--datasets", default=os.path.join(repo, "results", "datasets.csv"))
    ap.add_argument("--exp-prefix", default="")
    ap.add_argument("--out", default=os.path.join(repo, "results", "analysis", "selector"))
    ap.add_argument("--model", choices=["all", "train"], default="all",
                    help="deploy the tree trained on all matrices (final) or on the training split only "
                         "(so X10 measures held-out matrices honestly)")
    ap.add_argument("--header", default=os.path.join(repo, "include", "selector_generated.hpp"),
                    help="where to write the generated C++ (phase 2 writes the train-split model elsewhere "
                         "and builds X10 against it with -DGESPMM_SELECTOR_DIR)")
    ap.add_argument("--cases", default=None, help="generated test cases (default: tests/selector_cases.inc, "
                                                  "or next to --header when that is not the default)")
    a = ap.parse_args()
    if a.cases is None:
        default_header = os.path.join(repo, "include", "selector_generated.hpp")
        a.cases = (os.path.join(repo, "tests", "selector_cases.inc") if os.path.abspath(a.header) == default_header
                   else os.path.join(os.path.dirname(os.path.abspath(a.header)), "selector_cases.inc"))

    df = load.load_bench(a.raw)
    if a.exp_prefix:
        df = df[df["exp"].str.startswith(a.exp_prefix)]
    df = load.main_rows(df)  # the 5060 Ti, original numbering: X13 autotunes other GPUs, X14 relabeled copies
    feats = load.load_features(a.datasets)
    ds = selector.build(df, feats)
    if ds.samples.empty:
        print("no autotune candidates found (need X2 rows)")
        return 1
    ev = selector.evaluate(ds, df)
    all_mats = set(ds.samples["matrix"])
    seen = all_mats if a.model == "all" else set(ev["train"])
    final, _ = selector.fit(ds, seen, ev["depth"])
    meta = selector.meta_dict(ev, df)
    meta["deployed model"] = (f"depth {ev['depth']} (LOMO-on-train scores {', '.join(f'{d}: {v:.3f}' for d, v in ev['depth_scores'].items())}), "
                              f"trained on {'all ' + str(len(all_mats)) + ' matrices' if a.model == 'all' else 'the ' + str(len(seen)) + ' training-split matrices'}")
    meta["portfolio (train split)"] = ", ".join(selector.cfg_name(c) for c in ev["portfolio"])

    os.makedirs(os.path.dirname(os.path.abspath(a.header)), exist_ok=True)
    with open(a.header, "w") as f:
        f.write(selector.to_cpp(final, meta, sorted(seen), a.model))
    with open(a.cases, "w") as f:
        f.write(selector.test_cases_cpp(final, ds.samples))

    os.makedirs(a.out, exist_ok=True)
    import json
    with open(os.path.join(a.out, "deployed.json"), "w") as f:  # which matrices the deployed tree has seen
        json.dump({"model": a.model, "depth": ev["depth"], "trained_on": sorted(seen)}, f, indent=1)
    with open(os.path.join(a.out, "test_matrices.txt"), "w") as f:  # the X10 manifest (phase 2)
        f.write("\n".join(ev["test"]) + "\n")
    ev["held"].to_csv(os.path.join(a.out, "held_out.csv"), index=False)
    ev["lomo"].to_csv(os.path.join(a.out, "lomo.csv"), index=False)
    with open(os.path.join(a.out, "tree.txt"), "w") as f:
        f.write(selector.export_text(final, feature_names=selector.FEATURES))
    h = ev["held"]
    lines = ["# Selector report", ""] + [f"- **{k}:** {v}" for k, v in meta.items()] + ["", "## Held-out matrices", "",
             f"Test matrices: {', '.join(ev['test'])}", "", "| policy | geomean t_oracle / t_chosen [95% CI] | worst |", "|---|---|---|"]
    for k, label in (("selector", "learned selector"), ("fixed", f"best single config on train {ev['fixed']}"),
                     ("paper", "paper default (CF 2, RPB 8, VEC 1)"), ("knn", f"k-nearest neighbours (k = {selector.KNN_K}) over the portfolio"),
                     ("model", "traffic-model rule (widest slice that fits half the L2)"), ("cusparse_best", "best cuSPARSE algorithm")):
        g, lo, hi = stats.geomean_ci(h[f"q_{k}"])
        lines.append(f"| {label} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {h[f'q_{k}'].min():.3f} |")
    lines += [f"| perfect choice within the portfolio (ceiling) | {ev['ceiling_test']:.3f} | |", "",
              f"Leave-one-matrix-out over all {ds.samples['matrix'].nunique()} matrices: geomean {stats.geomean(ev['lomo']['q_selector']):.3f}, "
              f"worst {ev['lomo']['q_selector'].min():.3f}.", "", "## Deployed tree", "", "```", selector.export_text(final, feature_names=selector.FEATURES), "```"]
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:24]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
