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

SEL2: with `--exp-prefix Z2` the candidates include merge-path configs (label suffix `_mpI`, items = I); the
model is one kNN over a portfolio that may contain them, and the header's select_config(f, N, row_only) serves
both `auto` (row_only = false) and `selector` (row_only = true).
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
    ap.add_argument("--device", default=None, help="train on rows from the GPU whose name contains this (default: the main GPU, 5060 Ti)")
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
    df = load.main_rows(df, a.device)  # the 5060 Ti unless --device, original numbering: X13 autotunes other GPUs, X14 relabeled copies
    feats = load.load_features(a.datasets)
    ds = selector.build(df, feats)
    if ds.samples.empty:
        print("no autotune candidates found (need X2 rows)")
        return 1
    ev = selector.evaluate(ds, df)  # chooses the model (tree or kNN) by CV on the training matrices
    all_mats = set(ds.samples["matrix"])
    seen = all_mats if a.model == "all" else set(ev["train"])
    final = selector.fit_spec(ds, seen, ev["spec"])
    final_row = selector.fit_spec(ev["row_ds"], seen, ev["row_spec"])  # the dedicated row-split model (row_only)
    cv = sorted(ev["cv_scores"], key=lambda x: -x[1])
    meta = selector.meta_dict(ev, df)
    meta["deployed model"] = (f"{selector.spec_name(ev['spec'])}, chosen by leave-one-matrix-out CV on the training matrices "
                              f"({cv[0][1]:.3f}; next best: {selector.spec_name(cv[1][0])} {cv[1][1]:.3f}), "
                              f"trained on {'all ' + str(len(all_mats)) + ' matrices' if a.model == 'all' else 'the ' + str(len(seen)) + ' training-split matrices'}")
    meta["portfolio"] = ", ".join(selector.cfg_name(c) for c in final.port)
    rcv = sorted(ev["row_cv_scores"], key=lambda x: -x[1])
    meta["row-only model"] = (f"{selector.spec_name(ev['row_spec'])} over row-split configs against the row-split oracle, chosen by "
                              f"leave-one-matrix-out CV on the training matrices ({rcv[0][1]:.3f}); portfolio: "
                              + ", ".join(selector.cfg_name(c) for c in final_row.port))

    os.makedirs(os.path.dirname(os.path.abspath(a.header)), exist_ok=True)
    with open(a.header, "w") as f:
        f.write(selector.to_cpp(final, meta, sorted(seen), a.model, final_row))
    with open(a.cases, "w") as f:
        f.write(selector.test_cases_cpp(final, ds.samples, final_row))

    os.makedirs(a.out, exist_ok=True)
    import json
    with open(os.path.join(a.out, "deployed.json"), "w") as f:  # which matrices the deployed tree has seen
        json.dump({"model": a.model, "spec": ev["spec"], "trained_on": sorted(seen)}, f, indent=1)
    with open(os.path.join(a.out, "test_matrices.txt"), "w") as f:  # the X10 manifest (phase 2)
        f.write("\n".join(ev["test"]) + "\n")
    ev["held"].to_csv(os.path.join(a.out, "held_out.csv"), index=False)
    ev["lomo"].to_csv(os.path.join(a.out, "lomo.csv"), index=False)
    pd_cv = __import__("pandas").DataFrame([{"model": selector.spec_name(sp), "cv_train": sc} for sp, sc in cv])
    pd_cv.to_csv(os.path.join(a.out, "model_selection.csv"), index=False)
    deployed_text = (selector.export_text(final.clf, feature_names=selector.FEATURES) if isinstance(final, selector.TreeModel)
                     else f"{final.k}-NN over {len(final.port)} configs ({', '.join(selector.cfg_name(c) for c in final.port)}); {len(final.X)} training samples\n")
    with open(os.path.join(a.out, "tree.txt"), "w") as f:
        f.write(deployed_text)
    h = ev["held"]
    lines = ["# Selector report", ""] + [f"- **{k}:** {v}" for k, v in meta.items()] + ["", "## Held-out matrices", "",
             f"Test matrices: {', '.join(ev['test'])}", "", "| policy | geomean t_oracle / t_chosen [95% CI] | worst |", "|---|---|---|"]
    for k, label in (("selector", f"learned model, merge members allowed = `auto` ({selector.spec_name(ev['spec'])})"),
                     ("selector_row", f"dedicated row-split model = `selector` ({selector.spec_name(ev['row_spec'])})"),
                     ("selector_old", "old `selector` (the sweep's own `selector` rows, same cells)"),
                     ("auto_old", "old `auto` (R1 merge config, else 3-NN over row splits; the sweep's own `auto` rows)"), ("fixed", f"best single config on train {ev['fixed']}"),
                     ("paper", "paper default (CF 2, RPB 8, VEC 1)"), ("knn", f"k-nearest neighbours (k = {selector.KNN_K}) over the portfolio"),
                     ("model", "traffic-model rule (widest slice that fits half the L2)"), ("cusparse_best", "best cuSPARSE algorithm")):
        g, lo, hi = stats.geomean_ci(h[f"q_{k}"])
        lines.append(f"| {label} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {h[f'q_{k}'].min():.3f} |")
    real = h["family"].isin(["snap", "gnn"])
    lomo = ev["lomo"]
    lreal = lomo["family"].isin(["snap", "gnn"])
    sp = lambda x: stats.geomean(x)  # noqa: E731
    summary = [
        f"held-out, all ({len(h)} samples, {h['matrix'].nunique()} matrices): geomean t_oracle/t_chosen {stats.geomean(h['q_selector']):.3f}",
        f"held-out, real graphs (snap + gnn; {int(real.sum())} samples, {h[real]['matrix'].nunique()} matrices): {stats.geomean(h[real]['q_selector']):.3f}",
        f"LOMO, all ({len(lomo)} samples): {stats.geomean(lomo['q_selector']):.3f}, worst {lomo['q_selector'].min():.3f}",
        f"LOMO, real graphs ({int(lreal.sum())} samples): {stats.geomean(lomo[lreal]['q_selector']):.3f}",
        f"held-out `auto` speedup over best cuSPARSE (geomean t_cusparse_best / t_auto; the deployable estimate), all: {sp(h['speedup_cusparse']):.3f}, real graphs: {sp(h[real]['speedup_cusparse']):.3f}",
        f"same cells, old `auto` rows: all {sp(h['speedup_cusparse_auto_old']):.3f}, real graphs {sp(h[real]['speedup_cusparse_auto_old']):.3f}"
        f" (cells with an old `auto` row: {int(h['t_auto_old'].notna().sum())} of {len(h)})",
        f"held-out row model (`selector`) vs the all-config oracle: all {stats.geomean(h['q_selector_row']):.3f}, real {stats.geomean(h[real]['q_selector_row']):.3f}; "
        f"vs the row-split oracle: all {stats.geomean(h['qr_selector_row']):.3f}, real {stats.geomean(h[real]['qr_selector_row']):.3f}",
        f"old `selector` rows (same cells; {int(h['t_selector_old'].notna().sum())} of {len(h)} have one) vs the all-config oracle: all {stats.geomean(h['q_selector_old'].dropna()):.3f}, "
        f"real {stats.geomean(h[real]['q_selector_old'].dropna()):.3f}; vs the row-split oracle: all {stats.geomean(h['qr_selector_old'].dropna()):.3f}, real {stats.geomean(h[real]['qr_selector_old'].dropna()):.3f}",
        f"held-out geomean t_oracle/t_chosen, row-only model (`selector`): all {stats.geomean(h['q_selector_row']):.3f}, real {stats.geomean(h[real]['q_selector_row']):.3f}; "
        f"old `auto`: all {stats.geomean(h['q_auto_old']):.3f}, real {stats.geomean(h[real]['q_auto_old']):.3f}",
    ]
    lines += [f"| perfect choice within the portfolio (ceiling) | {ev['ceiling_test']:.3f} | |", ""] + [f"- {x}" for x in summary] + [
              "", f"Leave-one-matrix-out over all {ds.samples['matrix'].nunique()} matrices: geomean {stats.geomean(ev['lomo']['q_selector']):.3f}, "
              f"worst {ev['lomo']['q_selector'].min():.3f}.", "", "## Model selection (leave-one-matrix-out CV on the training matrices)", "",
              "| model | CV geomean t_oracle / t_chosen |", "|---|---|"] + [f"| {selector.spec_name(sp)} | {sc:.3f} |" for sp, sc in cv] + [
              "", "## Deployed model", "", "```", deployed_text, "```"]
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:28] + [""] + summary))
    print(f"portfolio: {meta['portfolio']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
