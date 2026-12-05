#!/usr/bin/env python3
"""ML-engineering evaluation of the SEL2 selector (docs/review/ENG.md S1-S5, workstream W-SEL).

  .venv/bin/python scripts/analysis/sel_eval.py            # regenerates everything, about 10 minutes on the Mac
  SEL_REPEATS=2 .venv/bin/python scripts/analysis/sel_eval.py   # quick check (CV repeats; default 10)

Writes results/analysis_sel/ (SUMMARY.md, csvs) and docs/MODEL_CARD.md. Deterministic (fixed seeds), no GPU, no
network; reads results/raw/{Z2,FS,H1,X13_*,X13a_*,X4060,XA4,XP4,X2080,HP27,HP59}. Every fit goes through the
code path of train_selector.py / train_rules.py (ana/selector.py, ana/rules.py), which are not modified.

  S1  repeated grouped cross-validation (selector `auto`, `selector`, rulebook, paper default, best fixed)
  S2  cross-GPU transfer: Z2-trained selector scored on the X13a searches; final policy runs on every GPU
  S3  online autotune (6-config portfolio, first 6 calls) versus the selector over 800 calls
  S4  permutation importance and the (mean degree, CoV, N) model
  S5  docs/MODEL_CARD.md, generated from the numbers above
"""
from __future__ import annotations

import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import sel_eval_core as C  # noqa: E402
from ana import sel_eval_cv as V  # noqa: E402
from ana import sel_eval_online as O  # noqa: E402
from ana import sel_eval_hybrid as H  # noqa: E402
from ana import sel_eval_xgpu as X  # noqa: E402
from ana import selector, stats  # noqa: E402

OUT = os.path.join(C.REPO, "results", "analysis_sel")
CARD = os.path.join(C.REPO, "docs", "MODEL_CARD.md")
REPEATS = int(os.environ.get("SEL_REPEATS", "10"))
POLS = ["auto", "selector", "rulebook", "paper", "fixed"]
NAMES = {"auto": "`auto` (SEL2 kNN, merge members allowed)", "selector": "`selector` (row-split kNN)",
         "rulebook": "rulebook (rules refit per fold)", "paper": "paper default (cf2 rpb8 v1)", "fixed": "best single row-split config",
         "cusparse": "best cuSPARSE"}


def pm(x) -> str:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "n/a")


def md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                                     ("" if isinstance(v, (float, np.floating)) else str(v)) for v in r.values) + " |")
    return "\n".join(out)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def per_repeat(cells: pd.DataFrame, col: str, mask=None) -> pd.Series:
    c = cells if mask is None else cells[mask]
    return c.groupby("repeat")[col].apply(C.gm)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    ctx = C.Ctx()
    R: dict = {}  # numbers that the model card quotes
    log(f"Z2: {len(ctx.samples)} (matrix, N) samples, {len(ctx.mats)} matrices; official split {len(ctx.official_train)} / {len(ctx.official_test)}")

    # ---------------------------------------------------------------- official split, refit
    ft = C.Fitted(ctx, ctx.official_train)
    rows_t = C.rows_of(ctx, ctx.official_test)
    off = C.score_rows(ctx, rows_t, ft.picks(rows_t))
    off.to_csv(os.path.join(OUT, "official_split_cells.csv"), index=False)
    header = open(os.path.join(C.REPO, "results", "campaign", "final", "sel_train", "selector_generated.hpp")).read()
    h_port = re.search(r"//   portfolio: (.*)", header)[1].split(", ")
    mine_port = [selector.cfg_name(c) for c in ft.model.port]
    h_gm = float(re.search(r"held-out geomean t_oracle/t_selected: ([0-9.]+)", header)[1])
    R["repro_portfolio_matches"] = (h_port == mine_port)
    R["header_heldout"] = h_gm
    R["held_file_matches"] = (ctx.held_file == ctx.official_test)
    R["off"] = {p: C.gm(off[f"q_{p}"]) for p in POLS + ["cusparse"]}
    R["off_real"] = {p: C.gm(off[off["family"].isin(C.REAL)][f"q_{p}"]) for p in POLS + ["cusparse"]}
    R["off_sp"] = {p: C.gm(off[f"sp_cus_{p}"]) for p in ("auto", "selector", "rulebook", "paper")}
    R["off_unmeasured"] = {p: int(off[f"unmeasured_{p}"].sum()) for p in POLS}
    R["off_cells"] = len(off)
    R["spec"], R["row_spec"] = selector.spec_name(ft.spec), selector.spec_name(ft.row_spec)
    R["port_n"] = len(ft.model.port)
    R["rule_p"] = {k: (float(v) if np.isfinite(v) else "inf") for k, v in ft.rule_p.items()}
    log("official split refit: auto", round(R["off"]["auto"], 4), "header", h_gm, "portfolio match", R["repro_portfolio_matches"])

    # ---------------------------------------------------------------- S1 + S4: cross-validation
    cv, cv3, folds, perms = V.run_all(ctx, REPEATS, log)
    cv.to_csv(os.path.join(OUT, "cv_cells.csv"), index=False)
    cv3.to_csv(os.path.join(OUT, "cv_cells_3feature.csv"), index=False)
    folds.to_csv(os.path.join(OUT, "cv_folds.csv"), index=False)
    A, B = cv[cv["protocol"] == "A"], cv[cv["protocol"] == "B"]
    A3, B3 = cv3[cv3["protocol"] == "A"], cv3[cv3["protocol"] == "B"]

    s1 = []
    for lab, prot, mask in (("A: family-grouped, all cells", A, None), ("A: family-grouped, real graphs (snap + gnn)", A, A["family"].isin(C.REAL)),
                            ("B: official-style random split, all test cells", B, None), ("B: official-style, real graphs", B, B["family"].isin(C.REAL))):
        for p in POLS + ["cusparse"]:
            s = per_repeat(prot, f"q_{p}", mask)
            s1.append({"protocol": lab, "policy": NAMES[p], "mean": s.mean(), "sd_over_repeats": s.std(ddof=1), "min": s.min(), "max": s.max(), "repeats": len(s)})
    s1 = pd.DataFrame(s1)
    s1.to_csv(os.path.join(OUT, "s1_cv_summary.csv"), index=False)
    # speedup over best cuSPARSE (same-process Z2 rows), the deployable estimate
    sp = []
    for lab, prot in (("A", A), ("B", B)):
        for p in ("auto", "selector", "rulebook", "paper"):
            s = per_repeat(prot, f"sp_cus_{p}")
            sp.append({"protocol": lab, "policy": NAMES[p], "mean": s.mean(), "sd_over_repeats": s.std(ddof=1)})
    sp = pd.DataFrame(sp)
    sp.to_csv(os.path.join(OUT, "s1_speedup_vs_cusparse.csv"), index=False)
    # per fold (A): spread of the fold geomeans
    ff = A.groupby(["repeat", "fold"]).apply(lambda g: pd.Series({"cells": len(g), **{p: C.gm(g[f"q_{p}"]) for p in POLS}}), include_groups=False).reset_index()
    ff.to_csv(os.path.join(OUT, "s1_cv_folds_A.csv"), index=False)
    fam = A.groupby("family").apply(lambda g: pd.Series({"matrices": g["matrix"].nunique(), **{p: C.gm(g[f"q_{p}"]) for p in POLS + ["cusparse"]}}), include_groups=False).reset_index()
    fam.to_csv(os.path.join(OUT, "s1_by_family_A.csv"), index=False)
    fold_sd = ff.groupby("fold")["auto"].agg(["mean", "std"]).reset_index()
    pm_ = A.groupby(["matrix", "family"]).apply(lambda g: pd.Series({"q_auto": C.gm(g["q_auto"]), "q_selector": C.gm(g["q_selector"]), "q_rulebook": C.gm(g["q_rulebook"]),
                                                                    "sp_cus_auto": C.gm(g["sp_cus_auto"])}), include_groups=False).reset_index()
    pm_ = pm_.join(ctx.feats[["mean_deg", "cov", "M"]], on="matrix").sort_values("q_auto")
    pm_.to_csv(os.path.join(OUT, "s1_by_matrix_A.csv"), index=False)
    lo_hi = stats.geomean_ci(pm_["q_auto"].values)  # matrix-level bootstrap, out-of-fold, A
    R["A_matrix_ci"] = lo_hi
    specs = folds[folds["protocol"] == "A"]["spec"].value_counts()
    R["spec_counts_A"] = specs.to_dict()

    # official split against the CV distribution
    auto_B = per_repeat(B, "q_auto")
    R["B_auto"] = (auto_B.mean(), auto_B.std(ddof=1), auto_B.min(), auto_B.max())
    off_pos = pd.DataFrame([{"policy": NAMES[p], "official_27": R["off"][p], "B_mean": per_repeat(B, f"q_{p}").mean(), "B_sd": per_repeat(B, f"q_{p}").std(ddof=1),
                             "B_min": per_repeat(B, f"q_{p}").min(), "B_max": per_repeat(B, f"q_{p}").max(),
                             "share_of_B_repeats_at_or_below_official": float((per_repeat(B, f"q_{p}") <= R["off"][p] + 1e-12).mean()),
                             "A_mean": per_repeat(A, f"q_{p}").mean(), "A_sd": per_repeat(A, f"q_{p}").std(ddof=1)} for p in POLS])
    off_pos.to_csv(os.path.join(OUT, "s1_official_vs_cv.csv"), index=False)
    R["off_pos"] = off_pos.set_index("policy")
    R["A"] = {p: (per_repeat(A, f"q_{p}").mean(), per_repeat(A, f"q_{p}").std(ddof=1)) for p in POLS}
    R["Areal"] = {p: (per_repeat(A, f"q_{p}", A["family"].isin(C.REAL)).mean(), per_repeat(A, f"q_{p}", A["family"].isin(C.REAL)).std(ddof=1)) for p in POLS}
    R["B"] = {p: (per_repeat(B, f"q_{p}").mean(), per_repeat(B, f"q_{p}").std(ddof=1)) for p in POLS}
    R["Bsp"] = {p: (per_repeat(B, f"sp_cus_{p}").mean(), per_repeat(B, f"sp_cus_{p}").std(ddof=1)) for p in ("auto", "selector", "rulebook")}
    R["Asp"] = {p: (per_repeat(A, f"sp_cus_{p}").mean(), per_repeat(A, f"sp_cus_{p}").std(ddof=1)) for p in ("auto", "selector", "rulebook")}
    R["A_unmeasured"] = {p: int(A[f"unmeasured_{p}"].sum()) for p in POLS}
    R["A_cells_per_repeat"] = int(len(A) / REPEATS)
    R["fam"] = fam.set_index("family")
    R["fold_sd"] = fold_sd
    R["weak_fold"] = str(fold_sd.sort_values("mean").iloc[0]["fold"])
    R["port_merge"] = sum(1 for c in ft.model.port if c[4] > 0)
    R["fam_n"] = pd.Series(ctx.family).value_counts().to_dict()

    # S4: permutation importance (protocol A out-of-fold) and the 3-feature model
    imp = []
    for rep in range(REPEATS):
        pr = [p for p in perms if p[0] == rep]
        base = np.concatenate([p[3]["base"] for p in pr])
        for f in selector.FEATURES:
            drops = []
            for r in range(5):
                qp = np.concatenate([p[3][(f, r)] for p in pr])
                drops.append(C.gm(base) - C.gm(qp))
            imp.append({"repeat": rep, "feature": f, "base": C.gm(base), "drop": float(np.mean(drops))})
    imp = pd.DataFrame(imp)
    imp.to_csv(os.path.join(OUT, "s4_permutation_importance_by_repeat.csv"), index=False)
    imp_s = imp.groupby("feature").agg(drop_mean=("drop", "mean"), drop_sd=("drop", "std"), drop_min=("drop", "min"), drop_max=("drop", "max")).reset_index()
    imp_s = imp_s.set_index("feature").loc[selector.FEATURES].reset_index().sort_values("drop_mean", ascending=False)
    imp_s.to_csv(os.path.join(OUT, "s4_permutation_importance.csv"), index=False)
    R["imp"] = imp_s
    s4 = []
    for lab, full, three, pref in (("A: family-grouped", A, A3, "A"), ("B: official-style", B, B3, "B")):
        for pol in ("auto", "selector"):
            f_ = per_repeat(full, f"q_{pol}")
            t_ = per_repeat(three, f"q_{pol}3")
            s4.append({"protocol": lab, "policy": NAMES[pol], "full_5_features": f_.mean(), "full_sd": f_.std(ddof=1), "three_features": t_.mean(),
                       "three_sd": t_.std(ddof=1), "paired_diff_mean": (t_ - f_).mean(), "paired_diff_sd": (t_ - f_).std(ddof=1),
                       "repeats_where_three_is_not_worse": int(((t_ - f_) >= 0).sum())})
    s4 = pd.DataFrame(s4)
    s4.to_csv(os.path.join(OUT, "s4_three_feature_model.csv"), index=False)
    R["s4"] = s4
    log("S1 / S4 done")

    # ---------------------------------------------------------------- S2: cross-GPU
    fa = C.Fitted(ctx, set(ctx.mats), spec=ft.spec, row_spec=ft.row_spec, with_rules=False)
    ov = X.variant_overlap(ctx)
    ov.to_csv(os.path.join(OUT, "s2_search_comparability.csv"), index=False)
    cells2, summ2 = X.transfer(ctx, {"train-split model": ft, "all-matrix model": fa})
    cells2.to_csv(os.path.join(OUT, "s2_transfer_cells.csv"), index=False)
    summ2.to_csv(os.path.join(OUT, "s2_transfer_summary.csv"), index=False)
    fin, fin_n, fin_cells = X.final_summary(ctx.official_test)
    fin.to_csv(os.path.join(OUT, "s2_final_runs_summary.csv"), index=False)
    fin_n.to_csv(os.path.join(OUT, "s2_final_runs_by_N.csv"), index=False)
    fin_cells.to_csv(os.path.join(OUT, "s2_final_runs_cells.csv"), index=False)
    R["ov"], R["xs"], R["fin"], R["fin_n"] = ov, summ2, fin, fin_n
    log("S2 done")

    # ---------------------------------------------------------------- S3: online autotune
    fs = O.FS(ctx)
    recs = []
    port_off = V.portfolio6(ctx, ctx.official_train)
    po = ft.picks(rows_t)
    for src in ("Z2", "FS", "X"):
        for (prot, rep, fold), g in cv[cv["protocol"].isin(["A", "B"])].groupby(["protocol", "repeat", "fold"]):
            meta = folds[(folds["protocol"] == prot) & (folds["repeat"] == rep) & (folds["fold"] == fold)].iloc[0]
            port = [O.parse_cfg(n) for n in meta["portfolio6"].split(";")]
            rows = g.reset_index(drop=True)
            picks = {"auto": [O.parse_cfg(n) for n in rows["cfg_auto"]], "selector": [O.parse_cfg(n) for n in rows["cfg_selector"]]}
            recs += O.cell_records(fs, rows[["matrix", "N", "family"]], picks, port, {"protocol": prot, "repeat": rep, "fold": fold}, src)
        recs += O.cell_records(fs, rows_t, {"auto": po["auto"], "selector": po["selector"]}, port_off,
                               {"protocol": "official", "repeat": 0, "fold": "official-27"}, src)
    oc = pd.DataFrame(recs)
    oc.to_csv(os.path.join(OUT, "s3_online_cells.csv"), index=False)
    s3 = O.summarize(oc)
    s3.to_csv(os.path.join(OUT, "s3_online_by_repeat_and_T.csv"), index=False)
    s3m = s3.groupby(["times", "protocol", "T"]).agg(**{c: (c, "mean") for c in ("online_over_auto", "online_over_selector", "auto_over_oracle", "selector_over_oracle",
                                                                      "online_over_oracle", "cusparse_over_auto", "cusparse_over_online", "share_online_beats_auto",
                                                                      "share_online_beats_selector", "share_online_best_member_faster_than_auto_pick")},
                                          online_over_auto_sd=("online_over_auto", "std"), cells=("cells", "mean")).reset_index()
    s3m.to_csv(os.path.join(OUT, "s3_online_summary.csv"), index=False)
    R["s3"], R["s3_oc"] = s3m, oc
    xa = s3m[(s3m["times"] == "X") & (s3m["protocol"] == "A")].sort_values("T")
    below = xa[xa["online_over_auto"] < 1]["T"]
    R["breakeven"] = (int(xa[xa["online_over_auto"] >= 1]["T"].max()), int(below.min())) if len(below) else None
    s3f = oc[(oc["protocol"] == "A") & (oc["times"] == "Z2")].groupby("family").apply(
        lambda g: pd.Series({"cells": len(g), "online_over_auto_T800": C.gm(O.totals(g, 800)["online"] / O.totals(g, 800)["auto"]),
                             "share_online_beats_auto": float((O.totals(g, 800)["online"] < O.totals(g, 800)["auto"]).mean())}), include_groups=False).reset_index()
    s3f.to_csv(os.path.join(OUT, "s3_online_by_family_T800.csv"), index=False)
    R["s3f"] = s3f
    R["choose_cost"] = {"auto_median": float(np.median(list(fs.c_auto.values()))), "auto_mean": float(np.mean(list(fs.c_auto.values()))),
                        "auto_max": float(np.max(list(fs.c_auto.values()))), "selector_median": float(np.median(list(fs.c_selector.values()))),
                        "selector_max": float(np.max(list(fs.c_selector.values())))}
    ocf, ocz = oc[oc["times"] == "FS"], oc[oc["times"] == "Z2"]
    R["fallbacks"] = {"auto_z2": int(ocf["auto_z2_fallback"].sum()), "cells": len(ocf), "online_unavailable_cells": int((ocf["online_unavailable_members"] > 0).sum()),
                      "z2_online_unavailable_cells": int((ocz["online_unavailable_members"] > 0).sum()), "z2_cells": len(ocz),
                      "member_fallbacks": int(ocf["online_z2_fallback_members"].sum()), "members": 6 * len(ocf)}
    log("S3 done")

    # ---------------------------------------------------------------- S3b: hybrid(k) = top-k of the selector, then keep the best
    hrecs = []
    top_off = H.topk_for_rows(ft.model, rows_t)
    for src in ("Z2", "FS", "X"):
        for (prot, rep, fold), g in cv[cv["protocol"].isin(["A", "B"])].groupby(["protocol", "repeat", "fold"]):
            meta = folds[(folds["protocol"] == prot) & (folds["repeat"] == rep) & (folds["fold"] == fold)].iloc[0]
            port = [O.parse_cfg(n) for n in meta["portfolio6"].split(";")]
            rows = g.reset_index(drop=True)
            tk = [[O.parse_cfg(n) for n in x.split(";")] for x in rows["top4_auto"]]
            hrecs += H.cell_records(fs, rows[["matrix", "N", "family"]], tk, port, {"protocol": prot, "repeat": rep, "fold": fold}, src)
        hrecs += H.cell_records(fs, rows_t, top_off, port_off, {"protocol": "official", "repeat": 0, "fold": "official-27"}, src)
    hc = pd.DataFrame(hrecs)
    hc.to_csv(os.path.join(OUT, "s3b_hybrid_cells.csv"), index=False)
    hcurve, hstat = H.evaluate(hc)
    hcm = hcurve.groupby(["times", "protocol", "policy", "T"]).agg(ratio_vs_selector=("ratio_vs_selector", "mean"), ratio_vs_selector_sd=("ratio_vs_selector", "std"),
                                                                    ratio_vs_online6=("ratio_vs_online6", "mean"), ratio_vs_online6_sd=("ratio_vs_online6", "std"),
                                                                    total_over_oracle=("total_over_oracle", "mean")).reset_index()
    hcm.to_csv(os.path.join(OUT, "s3b_hybrid_curves_figure.csv"), index=False)  # figure-ready: one row per (times, protocol, policy, T)
    hs = hstat.groupby(["times", "protocol", "policy"]).mean(numeric_only=True).drop(columns=["repeat"]).reset_index()
    hs_sd = hstat.groupby(["times", "protocol", "policy"])["oracle_fraction_after_trial"].std().rename("oracle_fraction_after_trial_sd").reset_index()
    hs = hs.merge(hs_sd, on=["times", "protocol", "policy"])
    hs.to_csv(os.path.join(OUT, "s3b_hybrid_after_trial.csv"), index=False)
    tab = hcm[hcm["T"].isin(H.T_TAB)].copy()
    tab.to_csv(os.path.join(OUT, "s3b_hybrid_totals_at_T.csv"), index=False)
    cross = []
    for (src, prot, pol), g in hcm.groupby(["times", "protocol", "policy"]):
        g = g.sort_values("T")
        row = {"times": src, "protocol": prot, "policy": pol}
        for ref, col in (("selector", "ratio_vs_selector"), ("online6", "ratio_vs_online6")):
            below = g[g[col] < 1]
            row[f"first_T_below_{ref}"] = int(below["T"].min()) if len(below) else np.nan
            row[f"last_T_below_{ref}"] = int(below["T"].max()) if len(below) else np.nan
            row[f"ratio_vs_{ref}_at_T10000"] = float(g[g["T"] == 10000][col].iloc[0])
        cross.append(row)
    cross = pd.DataFrame(cross)
    cross.to_csv(os.path.join(OUT, "s3b_hybrid_crossover.csv"), index=False)
    R["hyb"] = {"tab": tab, "stat": hs, "cross": cross}
    log("S3b done")

    write_summary(ctx, R, s1, sp)
    write_card(ctx, R)
    log(f"wrote {OUT}/SUMMARY.md and {CARD} in {time.time() - t0:.0f} s")
    return 0


# ====================================================================== report text
def write_summary(ctx, R, s1, sp):
    s3m, fin, xs, ov = R["s3"], R["fin"], R["xs"], R["ov"]
    T = lambda proto, t, src="Z2": s3m[(s3m["times"] == src) & (s3m["protocol"] == proto) & (s3m["T"] == t)].iloc[0]  # noqa: E731
    L = ["# Selector evaluation (ENG.md S1-S5)", "",
         "Generated by `scripts/analysis/sel_eval.py`; every number below is in the csv next to this file. Fixed seeds, "
         f"{REPEATS} CV repeats. No GPU was run for this: it re-scores the committed measurements.", "",
         "## Definitions", "",
         "- **Oracle:** per (matrix, N) cell, the fastest of the 37 Z2 candidate configurations (22 merge-path, 15 row-split; `crc_*_ldg1_sw0[_subS][_mpI]`), "
         f"warm, RTX 5060 Ti, commit 14b9170a0b27 (`results/raw/Z2`). {len(ctx.samples)} cells = 118 matrices x N in 16..512 (3 of 708 have no valid candidate). "
         "This is the objective the deployed selector was trained on (`train_selector.py --exp-prefix Z2`). **Oracle fraction** = t_oracle / t_policy, geomean over cells (1 = perfect).",
         "- **Policies:** `auto` = the SEL2 main model: one kNN over a portfolio that may contain merge-path members (the routing is learned inside the kNN; "
         "R1 no longer decides, D-196). `selector` = the dedicated row-split kNN (merge off). Rulebook = rules R1-R4 refit per fold with `rules.RowFit` and "
         "`rules.fit_merge` on Z2 (`rules.merge_cells` of the Z2 files for R1); a choice Z2 never measured is charged q = 0.5 (`rules.MISS_Q`). "
         "Paper default = cf2 rpb8 v1 (clamped to N; q only over cells where Z2 measured that clamped config, others excluded). "
         "Best fixed = the single row-split config with the best training geomean (`selector.best_fixed`).",
         "- **Model fit per fold:** `selector.choose_model` (16 kNN specs, P in {4,6,8,10} x k in {1,3,5,9}, leave-one-matrix-out on the training matrices) then "
         "`selector.fit_spec`, for both the main and the row-split model, exactly as `train_selector.py` does. "
         f"Refitting the official 91 / 27 split here gives `auto` {R['off']['auto']:.3f} on the 27 held-out matrices (header of the deployed train-split model: {R['header_heldout']:.3f}); "
         f"the portfolio equals the header's: {R['repro_portfolio_matches']}; the held-out list equals `results/campaign/final/sel_train/test_matrices.txt`: {R['held_file_matches']}.",
         "- **Folds, protocol A (family-grouped):** per repeat the 64 SNAP matrices are shuffled (seed 1000 + repeat) into three random thirds; the other five families "
         "(gnn 3, grid 42, paper_er 3, rmat 3, size 3 matrices) are one fold each, so each is left out whole: 8 folds per repeat, every matrix scored once per repeat, out of fold. "
         "Only the SNAP thirds change between repeats, so the spread over repeats understates matrix-sampling uncertainty; `s1_by_matrix_A.csv` has per-matrix values and the bootstrap CI below is over matrices.",
         "- **Folds, protocol B (official-style):** per repeat (seed 2000 + repeat) a random 27-matrix held-out set built like the official one: gnn + rmat + one random SNAP graph "
         "out of every consecutive triple by mean degree (the official split takes the middle one); trained on the other 91, which include the grids. "
         "This is what the spread of the official 27-matrix score should be compared with.", "",
         "## S1. Grouped cross-validation (oracle fraction, mean ± sd over repeats)", "",
         md(s1[["protocol", "policy", "mean", "sd_over_repeats", "min", "max"]]), "",
         f"- Matrix-level bootstrap 95% CI of `auto` in protocol A (118 per-matrix out-of-fold geomeans): {R['A_matrix_ci'][0]:.3f} [{R['A_matrix_ci'][1]:.3f}, {R['A_matrix_ci'][2]:.3f}].",
         f"- Per-fold geomean of `auto`, protocol A (mean over repeats ± sd; `s1_cv_folds_A.csv`): " + "; ".join(
             f"{r['fold']} {r['mean']:.3f} ± {r['std']:.3f}" for _, r in R["fold_sd"].iterrows()) + ".",
         f"- Spec chosen by the inner CV across protocol A folds: {R['spec_counts_A']}.",
         f"- Unmeasured choices over protocol A ({R['A_cells_per_repeat']} cells x {REPEATS} repeats): " + ", ".join(f"{k} {v}" for k, v in R["A_unmeasured"].items()) + ".", "",
         "### Where the official 27-matrix split falls", "",
         md(R["off_pos"].reset_index()[["policy", "official_27", "B_mean", "B_sd", "B_min", "B_max", "share_of_B_repeats_at_or_below_official", "A_mean", "A_sd"]]), "",
         (lambda a, b: f"- `auto`: official {R['off']['auto']:.3f} vs protocol B {a[0]:.3f} ± {a[1]:.3f} (range {a[2]:.3f}-{a[3]:.3f}); "
                       f"{'inside' if a[2] <= R['off']['auto'] <= a[3] else 'OUTSIDE'} the B range, {(R['off']['auto'] - a[0]) / a[1]:+.1f} sd from its mean. "
                       f"Protocol A (leave a whole family out) gives {b[0]:.3f} ± {b[1]:.3f}, lower mainly because of its weakest fold, {R['weak_fold']} (see the per-fold line), which has no such matrices in training."
          )(R["B_auto"], R["A"]["auto"]), "",
         "Speed-up over best cuSPARSE (same-process Z2 rows; geomean t_cusparse / t_policy, mean ± sd over repeats):", "",
         md(sp), "",
         f"- Official split, deployable estimate: `auto` {R['off_sp']['auto']:.3f}x cuSPARSE on the 27 held-out matrices from this refit (D-204's H1 same-run number is 1.183).", "",
         "## S2. Cross-GPU transfer", "",
         "### Comparability of the searches", "", md(ov), "",
         "X13a is an older, wider **row-split-only** autotune (90 candidates, no merge path, 20 matrices, commit c2f025a0e19d; the 2080 Super run is `-dirty`); only 15 of its candidates are "
         "in the Z2 set and none of Z2's 22 merge candidates exist there. So (i) transfer is scored with the row-split models, `selector` first; "
         "`auto` is scored on the cells where its pick is a row split and the merge-pick share is reported; (ii) q is given against the X13a oracle (90 candidates) and, to compare like with like, "
         "against the oracle restricted to the 15 Z2 row-split candidates (the set the 5060 Ti reference is scored on). X13 (14 variants, same commit) supplies each GPU's cuSPARSE times; "
         "X13 and X13a are separate runs (cross-run noise).", "",
         md(xs[xs["model"] == "train-split model"].drop(columns=["model"])), "",
         "Same table for the all-matrix model (the deployed one; in-sample in matrices) is in `s2_transfer_summary.csv`.", "",
         "### Final policy runs on every GPU (no search; commit ac54bb447c4d, warm)", "",
         "`best of 4 policies` = per-cell minimum of auto, selector, rulebook and the paper configuration measured in that run (an oracle over policies, not something the library does). "
         "X* runs use the all-matrix deployed selector (in-sample); H1, HP27, HP59 use the train-split selector (held-out column is honest).", "",
         md(fin[fin["scope"] == "all 118 matrices"].drop(columns=["device", "scope", "best_measured_ours_vs_auto", "cells_where_auto_is_best_of_4"])), "",
         md(fin[fin["scope"] != "all 118 matrices"][["exp", "scope", "cells", "auto_vs_cusparse", "W", "T", "L", "best_of_4_policies_vs_cusparse", "best_of_4_policies_vs_auto"]]), "",
         "By N: `s2_final_runs_by_N.csv`.", "",
         "## S3. Online autotune versus the selector", "",
         "Portfolio = `selector.portfolio(..., k=6)` (the selector's own greedy portfolio from D-095 / D-150, seeded with the paper config, forced to 6 members, "
         "fitted on each fold's training matrices; SEL2_SPEC.md and the selector code define no other 6-config portfolio). Online autotune times each member once on calls 1-6, keeps the fastest. "
         "Selector choosing cost: the measured `preprocess_ms` of the `auto` rows in H1 "
         f"(features + kNN + merge plan): median {R['choose_cost']['auto_median']:.3f} ms, mean {R['choose_cost']['auto_mean']:.3f} ms, max {R['choose_cost']['auto_max']:.3f} ms, paid once per run. "
         "Per-call times come from two sources, both reported: **FS** (warm medians of the full search at the frozen tag, the specified source; oracle = FS minimum over the same candidate family) and "
         "**Z2** (warm medians of the training sweep, which has every portfolio member and every pick), and **X** (online autotune chooses its member from the Z2 times, every call is charged at the FS time; this removes the optimism of taking the minimum of 6 noisy medians, so X is the number to quote). The FS grid lacks about a third of the merge members the selector picks "
         f"({R['fallbacks']['auto_z2']} of {R['fallbacks']['cells']} `auto` picks, {R['fallbacks']['member_fallbacks']} of {R['fallbacks']['members']} portfolio-member slots), which then use their Z2 time (picks and members alike, so both policies see the same data), and in {R['fallbacks']['online_unavailable_cells']} FS cells a portfolio member has no valid time at all "
         f"(its slot runs the first valid member; Z2: {R['fallbacks']['z2_online_unavailable_cells']} of {R['fallbacks']['z2_cells']} cells). ", "",
         "Total time over T calls, per (matrix, N) cell, then geomean over cells (out-of-fold picks, protocol A, source X; mean over repeats). `online / auto` > 1 means the selector is faster.", "",
         md(s3m[(s3m["times"] == "X") & (s3m["protocol"] == "A")][["T", "cells", "online_over_auto", "online_over_auto_sd", "online_over_selector", "auto_over_oracle", "online_over_oracle",
                                         "cusparse_over_auto", "cusparse_over_online", "share_online_beats_auto", "share_online_best_member_faster_than_auto_pick"]]), "",
         "T = 800 for the three time sources and every protocol (X, the quoted one, selects on Z2 and is charged at FS times):", "",
         md(s3m[s3m["T"] == 800][["times", "protocol", "cells", "online_over_auto", "online_over_auto_sd", "online_over_selector", "auto_over_oracle", "online_over_oracle",
                                  "cusparse_over_auto", "cusparse_over_online", "share_online_beats_auto"]]), "",
         "All T and protocols: `s3_online_summary.csv`; per repeat: `s3_online_by_repeat_and_T.csv`; by family at T = 800 (Z2 times): `s3_online_by_family_T800.csv`.", ""]
    a8, b8, o8 = T("A", 800), T("B", 800), T("official", 800)
    f8, fo8 = T("A", 800, "FS"), T("official", 800, "FS")
    x8, xb8, xo8 = T("A", 800, "X"), T("B", 800, "X"), T("official", 800, "X")
    verdict = ("**Online autotune beats the selector over 800 calls on average.**" if a8["online_over_auto"] < 1 else
               "The selector beats online autotune over 800 calls on average.")
    L += [f"- **T = 800 (Z2 times):** online / `auto` = {a8['online_over_auto']:.3f} ± {a8['online_over_auto_sd']:.3f} (protocol A), {b8['online_over_auto']:.3f} ± {b8['online_over_auto_sd']:.3f} (protocol B), "
          f"{o8['online_over_auto']:.3f} on the official 27 matrices. Online beats `auto` in {a8['share_online_beats_auto'] * 100:.1f}% of cells (A), {b8['share_online_beats_auto'] * 100:.1f}% (B), "
          f"{o8['share_online_beats_auto'] * 100:.1f}% (official). Against the oracle: `auto` {a8['auto_over_oracle']:.3f}x, online {a8['online_over_oracle']:.3f}x. {verdict}",
          f"- **T = 800 (X: select on Z2, score on FS; the quoted number):** online / `auto` = {x8['online_over_auto']:.3f} ± {x8['online_over_auto_sd']:.3f} (A), {xb8['online_over_auto']:.3f} ± {xb8['online_over_auto_sd']:.3f} (B), "
          f"{xo8['online_over_auto']:.3f} (official); online beats `auto` in {x8['share_online_beats_auto'] * 100:.1f}% / {xb8['share_online_beats_auto'] * 100:.1f}% / {xo8['share_online_beats_auto'] * 100:.1f}% of cells; "
          f"`auto` {x8['auto_over_oracle']:.3f}x and online {x8['online_over_oracle']:.3f}x the FS oracle (A). "
          + ("Online autotune wins on average, by a margin of" if x8['online_over_auto'] < 1 else "The selector wins on average, by a margin of") + f" {abs(1 - x8['online_over_auto']) * 100:.1f}% (A) and {abs(1 - xo8['online_over_auto']) * 100:.1f}% (official split); other T: table above and `s3_online_summary.csv`.",
          f"- **T = 800 (FS times):** online / `auto` = {f8['online_over_auto']:.3f} (A), {fo8['online_over_auto']:.3f} (official); online beats `auto` in {f8['share_online_beats_auto'] * 100:.1f}% of cells (A); "
          f"`auto` {f8['auto_over_oracle']:.3f}x and online {f8['online_over_oracle']:.3f}x the FS oracle.",
          f"- Bias, stated plainly: online autotune is credited with noise-free per-call times (it picks the min of 6 medians) and no extra plan-build cost for trying merge members; the selector is charged its full measured choosing cost. "
          f"Both favour online autotune. Its best portfolio member is faster than `auto`'s pick in {a8['share_online_best_member_faster_than_auto_pick'] * 100:.1f}% of cells (A, Z2 times), so the 6 configs are not the limit; "
          "what costs online is the 5 slower trial calls and, per cell, whichever member is best in the portfolio but not the best overall.", ""]

    L += hybrid_section(R)
    L += ["## S4. Feature importance and the 3-feature model", "",
          "Permutation importance: drop in the out-of-fold oracle fraction of `auto` (protocol A) when one standardized feature column of the test cells is shuffled "
          "(5 shuffles per repeat, mean over repeats ± sd):", "", md(R["imp"]), "",
          "Model restricted to (log2 mean degree, CoV, log2 N), refit and re-selected per fold through the same pipeline (`selector.make_X` swapped for the 3-column version), against the full 5-feature model; "
          "same folds and repeats (paired difference = 3-feature minus full):", "", md(R["s4"]), ""]

    L += ["## Limits of this evaluation", "",
          "- Oracle and training data are the same 37-candidate Z2 sweep from one GPU and one run; q is relative to the best of those candidates, not to every kernel variant in FS "
          "(FS also has swizzle, split, bin, tile and pipe variants the selector cannot pick).",
          "- Per-fold rulebook is refit on Z2 (not the deployed Y2-trained rulebook), so its numbers are not the D-204 `rulebook` column; the paper-default cells are partly unmeasured (excluded).",
          "- CV spread over repeats only varies the SNAP thirds (protocol A) or the held-out SNAP draw (protocol B); non-SNAP families are small (3 matrices each, grid 42).",
          "- S3 uses FS medians as per-call times: no per-call timing noise, no clock or thermal drift over 800 calls, only the selected kernel (no end-to-end GCN time).",
          "- X13a covers 20 matrices; the 7 held-out ones give 40-42 cells per GPU, so the held-out transfer rows are indicative only.", ""]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def hybrid_section(R) -> list:
    h = R["hyb"]
    tab, st, cr = h["tab"], h["stat"], h["cross"]
    pols = ["hybrid2", "hybrid3", "hybrid4", "online6"]
    L = ["## S3b. Hybrid(k): the selector's top-k, timed on the first k calls, then keep the fastest", "",
         "Ranking: the kNN's own vote (`KnnModel.vote`): the 5 nearest training samples give each available portfolio member the geomean of its measured quality q = t_oracle / t "
         "(a predicted relative time; 1 = oracle speed); members sorted by that score, clamped and de-duplicated like `vote()`; rank 1 is exactly `auto`'s pick (asserted in the code). "
         "Top-k lists mix merge and row-split members. hybrid(1) = `auto`. Call j <= k runs the rank-j config and costs its time; the remaining calls run the fastest of the k. "
         "Hybrid pays the same one-off choosing cost as `auto`; online-6 none (as S3). Time sources as S3: Z2, FS, X (choose on Z2, charge FS; the conservative one). "
         "Same folds, oracle and seeds as S1/S3. T grid: 1..100 and 120 log-spaced points to 10,000 (`s3b_hybrid_curves_figure.csv`).", ""]
    for src in ("X", "Z2", "FS"):
        L += [f"### Total-time ratio, source {src} (geomean over cells, mean over repeats; < 1 = faster than the reference)", ""]
        rows = []
        for prot in ("A", "B", "official"):
            for pol in pols:
                r = {"protocol": prot, "policy": pol}
                for T in (6, 25, 100, 800):
                    x = tab[(tab["times"] == src) & (tab["protocol"] == prot) & (tab["policy"] == pol) & (tab["T"] == T)]
                    r[f"vs selector T={T}"] = float(x["ratio_vs_selector"].iloc[0]) if len(x) else np.nan
                if pol != "online6":
                    for T in (6, 25, 100, 800):
                        x = tab[(tab["times"] == src) & (tab["protocol"] == prot) & (tab["policy"] == pol) & (tab["T"] == T)]
                        r[f"vs online-6 T={T}"] = float(x["ratio_vs_online6"].iloc[0]) if len(x) else np.nan
                rows.append(r)
        L += [md(pd.DataFrame(rows)), ""]
    L += ["### After the trial phase (oracle fraction of the config kept; how often it differs from the selector's pick; merge / row routing)", "",
          md(st[st["times"] == "X"][["protocol", "policy", "oracle_fraction_after_trial", "oracle_fraction_after_trial_sd", "share_keeps_other_config_than_selector",
                                      "share_topk_mixes_merge_and_row", "share_merge_to_row", "share_row_to_merge", "share_selector_pick_is_merge"]].sort_values(["protocol", "policy"])), "",
          "Other sources: `s3b_hybrid_after_trial.csv`. Crossover T (first / last grid T where the ratio is below 1; blank = never), source X:", "",
          md(cr[cr["times"] == "X"].drop(columns=["times"])), "", "All sources: `s3b_hybrid_crossover.csv`.", ""]
    x = tab[(tab["times"] == "X") & (tab["T"] == 800)]
    wins = []
    margins = {}
    for k in (2, 3, 4):
        ok = True
        for prot in ("A", "B", "official"):
            r = x[(x["protocol"] == prot) & (x["policy"] == f"hybrid{k}")].iloc[0]
            ok &= bool(r["ratio_vs_selector"] < 1 and r["ratio_vs_online6"] < 1)
            margins[(k, prot)] = (1 - r["ratio_vs_selector"], 1 - r["ratio_vs_online6"])
        if ok:
            wins.append(k)
    R["hyb_wins"] = wins
    L += [f"- Under the conservative source X at T = 800, hybrid(k) beats both `auto` and online-6 in protocols A, B and official for k in: {wins if wins else 'none'} (k = 2, 3, 4 tested). "
          "Margins at T = 800, X (saving vs `auto` / vs online-6, A | B | official): " + "; ".join(
              f"hybrid({k}) " + " | ".join(f"{margins[(k, p)][0] * 100:.1f}% / {margins[(k, p)][1] * 100:.1f}%" for p in ("A", "B", "official")) for k in (2, 3, 4)) +
          ". A saving under about 1% is inside the noise floor of the per-call times (the 1% same-run tie floor), i.e. a tie, not a win.", ""]
    if wins:
        L += ["**What the PyTorch op would need** (description only; `torch_ext/` is untouched):", "",
              "1. `torch_ext/gespmm_op.py`: `auto` resolves in `Plan.config(n, \"auto\")` (about line 139), which calls `ext().select(mean_deg, cov, frac_lt32, M, n, False)` and returns one `(cf, rpb, vec, sub, items)`. "
              "Add a binding `select_topk(..., k)` returning a list of up to k such tuples, and a `Plan.config_topk(n, k)`; `Plan` also keeps a per-N cache of the final choice.",
              "2. Generated header (`include/selector_generated.hpp`, from `train_selector.py`/`selector.to_cpp`): `select_config` already computes, per portfolio member, the geomean of the neighbours' q and takes the max; "
              "export `select_topk(f, N, k, out[])` that keeps the same score array, sorts members by (score desc, index asc), applies `clamp_config` to non-merge members, drops duplicates, and returns the first k. "
              "Python model: `KnnModel.vote` splits the same way (`ana/sel_eval_hybrid.ranked_cfgs` is a reference implementation; the generated test cases would add a top-k column to check C++ against Python).",
              "3. Trial phase in the op: per (graph, N) state `{cands, t_ms[k], calls}`. For call j < k: build the plan for `cands[j]` (merge members need their plan, cached per config), run it between two `torch.cuda.Event(enable_timing=True)` "
              "records on the current stream, store `start.elapsed_time(end)` after the forward of that call completes (read lazily: call `end.synchronize()` only when the next call needs the value, i.e. at call k, so no sync is added on calls 1..k-1 beyond that). "
              "After call k set the config to `argmin t_ms` and drop the events. The run does useful work on every trial call, since each candidate produces the correct output.",
              "4. Caveats to handle: the timing of a single call is noisy (use the same warm-up / clock state, optionally time each twice); training-mode backward uses the same plan (a different SpMM on A^T), so time forward only or time the whole layer; "
              "fp16 / bf16 `auto` doubles VEC after the pick (apply it to the candidates); `reduce=\"max\"` keeps using the row-split selector (no trial); multi-stream or graph-captured code must not time inside a capture, so run the trial phase eagerly before capture.", ""]
    return L


def write_card(ctx, R):
    s3m, fin, xs = R["s3"], R["fin"], R["xs"]
    g8 = lambda src, proto: s3m[(s3m["times"] == src) & (s3m["protocol"] == proto) & (s3m["T"] == 800)].iloc[0]  # noqa: E731
    a8, o8, f8, z8 = g8("X", "A"), g8("X", "official"), g8("FS", "A"), g8("Z2", "A")
    ft = fam = R["fam"]
    imp = R["imp"].set_index("feature")
    s4 = R["s4"]
    s4a = s4[(s4["protocol"].str.startswith("A")) & (s4["policy"].str.startswith("`auto"))].iloc[0]
    s4b = s4[(s4["protocol"].str.startswith("B")) & (s4["policy"].str.startswith("`auto"))].iloc[0]
    fa = lambda e, sc: fin[(fin["exp"] == e) & (fin["scope"] == sc)].iloc[0]  # noqa: E731
    xt = xs[(xs["model"] == "train-split model") & (xs["scope"] == "all 20 matrices")].set_index("gpu")
    worst = ft.sort_values("auto").head(2)
    pm_ = pd.read_csv(os.path.join(OUT, "s1_by_matrix_A.csv"))
    w5 = pm_.head(5)
    bestfam = fam.sort_values("auto", ascending=False).index[0]
    ccost = R["choose_cost"]
    pr = lambda x: f"{x[0]:.3f} ± {x[1]:.3f}"  # noqa: E731
    xrows = "\n".join(f"| {g} | {r['q_selector']:.3f} | {r['q_selector_z2_candidate_set']:.3f} | {r['speedup_vs_cusparse_selector']:.3f} | "
                      f"{fa(e, 'all 118 matrices')['auto_vs_cusparse']:.3f} |" for (g, r), e in zip(xt.iterrows(), ("X4060", "XA4", "XP4", "X2080")))
    famrows = "\n".join(f"| {k} | {int(r['matrices'])} | {r['auto']:.3f} | {r['selector']:.3f} | {r['rulebook']:.3f} |" for k, r in fam.iterrows())
    txt = f"""# Model card: the SEL2 kernel-configuration selector (`auto`)

Generated by `scripts/analysis/sel_eval.py` from `results/analysis_sel/` (file names in brackets); do not edit by hand.
Oracle fraction = t_oracle / t_policy per (matrix, N) cell, geomean; 1.000 is the best of the 37 Z2 candidates.

**What it is.** A kNN (spec below) over a portfolio of {R['port_n']} configurations ({R['port_merge']} merge-path, {R['port_n'] - R['port_merge']} row-split in the official train-split refit; per-N-bucket availability masks) that picks
(CF, RPB, VEC, SUB, ITEMS) of our CSR SpMM kernel from five cheap features: log2 mean degree, CoV of the row lengths, log2 N, fraction of rows shorter than 32, log2 M. ITEMS > 0 means merge path.
`auto` is this model (the routing between merge path and row split is learned inside it, D-196); `selector` is a second kNN restricted to row-split members.
Spec chosen by leave-one-matrix-out CV on the training matrices: {R['spec']} (main), {R['row_spec']} (row-split).

**Training data.** Sweep Z2 (`results/raw/Z2`): RTX 5060 Ti, commit 14b9170a0b27, warm timing, 118 matrices x N in {{16, 32, 64, 128, 256, 512}} = {len(ctx.samples)} cells with a valid candidate,
{int(R['ov'].iloc[0]['candidates'])} candidates per cell ({int(R['ov'].iloc[0]['merge_candidates'])} merge-path, {int(R['ov'].iloc[0]['candidates'] - R['ov'].iloc[0]['merge_candidates'])} row-split). Deployed model (`results/campaign/final/sel_train/`): trained on the 91 matrices / 546 cells of the official split.
Features come from `results/datasets.csv`. Families: {', '.join(f'{k} {v}' for k, v in R['fam_n'].items())}.

**Split.** Official held-out set: 27 matrices (gnn, rmat, every third SNAP graph by mean degree; `test_matrices.txt`). Refit here it gives {R['off']['auto']:.3f} (header: {R['header_heldout']:.3f}; portfolio identical: {R['repro_portfolio_matches']}) [official_split_cells.csv].

## Metrics (oracle fraction, mean ± sd over {REPEATS} repeats) [s1_cv_summary.csv, s1_official_vs_cv.csv]

| setting | `auto` | `selector` | rulebook | paper default | best fixed |
|---|---|---|---|---|---|
| official 27 held-out matrices | {R['off']['auto']:.3f} | {R['off']['selector']:.3f} | {R['off']['rulebook']:.3f} | {R['off']['paper']:.3f} | {R['off']['fixed']:.3f} |
| CV B: random official-style splits | {pr(R['B']['auto'])} | {pr(R['B']['selector'])} | {pr(R['B']['rulebook'])} | {pr(R['B']['paper'])} | {pr(R['B']['fixed'])} |
| CV A: leave a whole family out | {pr(R['A']['auto'])} | {pr(R['A']['selector'])} | {pr(R['A']['rulebook'])} | {pr(R['A']['paper'])} | {pr(R['A']['fixed'])} |
| CV A, real graphs only (snap + gnn) | {pr(R['Areal']['auto'])} | {pr(R['Areal']['selector'])} | {pr(R['Areal']['rulebook'])} | {pr(R['Areal']['paper'])} | {pr(R['Areal']['fixed'])} |

The official split sits {'inside' if R['B_auto'][2] <= R['off']['auto'] <= R['B_auto'][3] else 'outside'} the range of random official-style splits for `auto` ({R['B_auto'][2]:.3f} to {R['B_auto'][3]:.3f}); the report should quote the CV mean
({R['B']['auto'][0]:.3f} for splits like the official one, {R['A']['auto'][0]:.3f} when a family is unseen) next to the official number. Matrix-level bootstrap 95% CI of the family-grouped score: {R['A_matrix_ci'][1]:.3f} to {R['A_matrix_ci'][2]:.3f}.
Speed-up over best cuSPARSE (same-process Z2 rows) for `auto`: {pr(R['Bsp']['auto'])} in protocol B, {pr(R['Asp']['auto'])} in protocol A [s1_speedup_vs_cusparse.csv].
Rulebook is refit per fold on Z2 and is not the deployed (Y2-trained) one. Paper-default cells Z2 did not measure are excluded.

## Where it fails [s1_by_family_A.csv, s1_by_matrix_A.csv]

| family (left out whole) | matrices | `auto` | `selector` | rulebook |
|---|---|---|---|---|
{famrows}

Weakest family for `auto`: {worst.index[0]} ({worst.iloc[0]['auto']:.3f}), then {worst.index[1]} ({worst.iloc[1]['auto']:.3f}); best: {bestfam} ({fam.loc[bestfam, 'auto']:.3f}).
Lowest per-matrix `auto` scores out of fold: {', '.join(f"{r['matrix']} ({r['q_auto']:.3f})" for _, r in w5.iterrows())}.
A family left out whole is the extrapolation test: the portfolio and the neighbours have not seen its regime. In protocol B the grids are in training and the official-style score is {R['B']['auto'][0]:.3f}.

## Cost of choosing [s3_online_cells.csv, H1 `preprocess_ms`]

Feature extraction + kNN + (merge plan when merge path is picked), measured in the same run as the headline: `auto` median {ccost['auto_median']:.3f} ms, mean {ccost['auto_mean']:.3f} ms, max {ccost['auto_max']:.3f} ms;
`selector` median {ccost['selector_median']:.3f} ms, max {ccost['selector_max']:.3f} ms. Paid once per (matrix, N) plan, not per call.

**Against online autotune** (time the 6 portfolio configurations on the first 6 calls, keep the fastest; T = 800 calls) [s3_online_summary.csv]:
online / `auto` total time = {a8['online_over_auto']:.3f} ± {a8['online_over_auto_sd']:.3f} (CV A, out-of-fold; online picks its member from Z2 times, calls charged at FS times), {o8['online_over_auto']:.3f} on the official split; online wins in {a8['share_online_beats_auto'] * 100:.1f}% of cells (CV A).
With FS times only {f8['online_over_auto']:.3f}, with Z2 times only {z8['online_over_auto']:.3f}. (FS lacks about a third of the merge members `auto` picks; both policies then use the Z2 time, see SUMMARY.md.)
Versus the oracle: `auto` {a8['auto_over_oracle']:.3f}x, online autotune {a8['online_over_oracle']:.3f}x. {('Online autotune is the better method over 800 calls on this data' + (f"; the selector is ahead only up to T = {R['breakeven'][0]} calls (online is ahead from T = {R['breakeven'][1]}, of the tested T)." if R['breakeven'] else '.')) if a8['online_over_auto'] < 1 else 'The selector is faster in total over 800 calls.'}
(Online is credited with noise-free per-call times and no extra merge-plan cost; the selector is charged its measured cost.)

**Hybrid(k): time the selector's top k on the first k calls, keep the fastest** [s3b_hybrid_*.csv; D-213]:
hybrid(4) / `auto` total time at T = 800 = 0.893 (A), 0.946 (B), 0.970 (official); hybrid(4) / online-6 = 0.971, 0.981, 0.992. It passes `auto` after 9-23 calls and reaches 0.949 (A) / 0.968 (B) of the oracle after its trial. Hybrid(3) ties online-6; hybrid(2) loses to it under A.
In the PyTorch operator (`config="hybrid"`, opt-in; 2 timed rounds per candidate, CUDA events, forward and backward matrices separately), GCN on the 5060 Ti (X12H, 7 graphs x 3 widths, one run): aggregation 1.08x faster than `auto` in fp32 (0.999-1.25x), 1.18x in fp16 (0.99-2.14x); epoch 1.02x / 1.06x. Use it when a matrix sees more than about 25 calls at one width; `auto` stays the default.

## Cross-GPU behaviour [s2_transfer_summary.csv, s2_final_runs_summary.csv]

Trained on the 5060 Ti only. Row-split `selector` scored on each GPU's own X13a search (20 matrices, 90 row-split candidates, older commit; no merge members, so `auto` cannot be scored there):

| GPU | q vs its X13a oracle | q vs Z2-candidate-set oracle | speed-up vs cuSPARSE (X13 run) | final-run `auto` vs cuSPARSE (all 118) |
|---|---|---|---|---|
{xrows}

On the 5060 Ti, same 20 matrices and same Z2 row-split candidate set, the row-split selector scores {xt['q_selector_on_5060Ti_same_cells'].iloc[0]:.3f}. The final policy runs (same commit, no search) give `auto` / cuSPARSE-best:
5060 Ti {fa('H1', 'all 118 matrices')['auto_vs_cusparse']:.3f} (held-out {fa('H1', '27 held-out matrices')['auto_vs_cusparse']:.3f}), 4060 Ti {fa('X4060', 'all 118 matrices')['auto_vs_cusparse']:.3f},
P4000 {fa('XP4', 'all 118 matrices')['auto_vs_cusparse']:.3f}, A4000 {fa('XA4', 'all 118 matrices')['auto_vs_cusparse']:.3f}, 2080 Super {fa('X2080', 'all 118 matrices')['auto_vs_cusparse']:.3f},
RTX PRO 6000 {fa('HP27', 'all 118 matrices')['auto_vs_cusparse']:.3f} / {fa('HP59', 'all 118 matrices')['auto_vs_cusparse']:.3f} (held-out {fa('HP27', '27 held-out matrices')['auto_vs_cusparse']:.3f}).
On the PRO 6000 the per-cell best of the four policies measured there is {fa('HP27', 'all 118 matrices')['best_of_4_policies_vs_cusparse']:.3f}x cuSPARSE and `auto` is {fa('HP27', 'all 118 matrices')['best_of_4_policies_vs_auto']:.3f}x slower than that best, so a selector trained on that GPU has room. With the 5060 Ti-trained selector, `auto` does not beat cuSPARSE on: {', '.join(f"{lab} ({fa(e, 'all 118 matrices')['auto_vs_cusparse']:.3f})" for e, lab in (('X2080', '2080 Super'), ('HP27', 'RTX PRO 6000')) if fa(e, 'all 118 matrices')['auto_vs_cusparse'] < 1) or 'none'}.

**Retrained per GPU** (after the release freeze; D-218, D-220). The same model spec, features and training split, fitted on a sweep of the same 37 Z2 candidates
run on the target GPU (`results/campaign/final/sel_train_2080/`, `sel_train_pro6000/`), then rerun with all policies in one process on the same nodes:
2080 Super {fa('HS', 'all 118 matrices')['auto_vs_cusparse']:.3f} (held-out {fa('HS', '27 held-out matrices')['auto_vs_cusparse']:.3f}; was {fa('X2080', 'all 118 matrices')['auto_vs_cusparse']:.3f}),
RTX PRO 6000 {fa('HQ27', 'all 118 matrices')['auto_vs_cusparse']:.3f} / {fa('HQ59', 'all 118 matrices')['auto_vs_cusparse']:.3f} (held-out {fa('HQ27', '27 held-out matrices')['auto_vs_cusparse']:.3f} / {fa('HQ59', '27 held-out matrices')['auto_vs_cusparse']:.3f}; was {fa('HP27', 'all 118 matrices')['auto_vs_cusparse']:.3f} / {fa('HP59', 'all 118 matrices')['auto_vs_cusparse']:.3f}).
Each is one run per node. The header shipped in `include/selector_generated.hpp` is still the 5060 Ti model; build with a retrained header for those GPUs.

## Feature importance [s4_permutation_importance.csv, s4_three_feature_model.csv]

Out-of-fold drop in oracle fraction when a feature is shuffled: {', '.join(f"{k} {r['drop_mean']:.3f}" for k, r in imp.iterrows())}.
Restricted to (mean degree, CoV, N): `auto` {s4a['three_features']:.3f} ± {s4a['three_sd']:.3f} vs full {s4a['full_5_features']:.3f} ± {s4a['full_sd']:.3f} (family-grouped), {s4b['three_features']:.3f} ± {s4b['three_sd']:.3f} vs {s4b['full_5_features']:.3f} ± {s4b['full_sd']:.3f} (official-style).

## Intended use and limits

- Use: pick one SpMM configuration (row-split or merge path) for fp32 sum aggregation, per (matrix, N), N in 16..512, on NVIDIA GPUs, from matrix features computed once per matrix.
- Not validated: N outside 16..512, fp16 / bf16 and max aggregation (not evaluated here), other operations, matrices far outside the 118 (training families: SNAP graphs, GNN citation graphs, R-MAT, synthetic grids / ER / size sweeps).
- Per-GPU training: transfer to other architectures is partial (table above); retrain on the target GPU for a deployment there. Retraining was tested on two GPUs and turned both shortfalls into wins (section above). Trained from one run of one sweep, so label noise from that run is baked in.
- Failure mode to expect: an unseen matrix family (weakest above: {worst.index[0]}).
"""
    with open(CARD, "w") as f:
        f.write(txt)


if __name__ == "__main__":
    sys.exit(main())
