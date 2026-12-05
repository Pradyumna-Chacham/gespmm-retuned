"""S2: cross-GPU behaviour of the selector trained on the RTX 5060 Ti (Z2).

(a) Transfer on the older full searches X13a_<gpu> (20 matrices x N in 16..512, 90 row-split candidates, no
    merge-path members, commit c2f025a0e19d; the 2080 Super's X13 baseline run is `-dirty`): the selector picks
    from matrix features alone, the pick is looked up in that GPU's own search, q = t_oracle(GPU) / t_pick(GPU).
(b) The final policy runs (same commit ac54bb447c4d, no search): auto vs cuSPARSE-best, and vs the per-cell
    best of the policies measured in that run.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import selector, stats
from . import sel_eval_core as C

X13_GPUS = [("rtx4060ti16g", "RTX 4060 Ti"), ("a4000", "RTX A4000"), ("p4000", "Quadro P4000"), ("rtx2080super", "RTX 2080 Super")]
FINAL_RUNS = [("H1", "RTX 5060 Ti (train-split selector)"), ("X4060", "RTX 4060 Ti"), ("XA4", "RTX A4000"), ("XP4", "Quadro P4000"),
              ("X2080", "RTX 2080 Super"), ("HP27", "RTX PRO 6000 (train-split selector)"), ("HP59", "RTX PRO 6000, second node"),
              ("HS", "RTX 2080 Super, selector retrained on it (D-218)"), ("HQ27", "RTX PRO 6000, selector retrained on it (D-220)"),
              ("HQ59", "RTX PRO 6000, retrained, second node")]


def commit_set(exp: str) -> str:
    fs = sorted(glob.glob(os.path.join(C.RAW, exp, "gpu_*.csv.meta.jsonl")))
    cs, models = set(), set()
    for f in fs:
        with open(f) as fh:
            for line in fh:
                d = json.loads(line)
                cs.add(d.get("git_commit", "?"))
                models.add(d.get("selector_model", "-"))
    return f"{'/'.join(sorted(cs))} (selector_model: {'/'.join(sorted(models))})"


def variant_overlap(ctx: C.Ctx) -> pd.DataFrame:
    """How comparable the variant sets of the searches are (CFG_RE candidates only)."""
    z2 = set(ctx.ds.cand.drop_duplicates(["cf", "rpb", "vec", "sub", "items"]).apply(lambda r: (r.cf, r.rpb, r.vec, r["sub"], r["items"]), axis=1))
    rows = []
    for exp in ["Z2", "FS"] + [f"X13a_{g}" for g, _ in X13_GPUS]:
        df = C.read_exp(exp)
        ds = selector.build(df, ctx.feats)
        cfgs = set(ds.cand.drop_duplicates(["cf", "rpb", "vec", "sub", "items"]).apply(lambda r: (r.cf, r.rpb, r.vec, r["sub"], r["items"]), axis=1))
        rows.append({"experiment": exp, "commit": commit_set(exp), "device": "/".join(sorted(df["device"].dropna().astype(str).unique())),
                     "matrices": ds.samples["matrix"].nunique(), "cells": len(ds.samples), "candidates": len(cfgs),
                     "merge_candidates": sum(1 for c in cfgs if c[4] > 0), "in_Z2_candidate_set": len(cfgs & z2),
                     "Z2_candidates_missing_here": len(z2 - cfgs)})
    return pd.DataFrame(rows)


def local_lomo(ds_g, mats) -> dict:
    """What a selector trained on that GPU's own search could do: leave-one-matrix-out over the 20 matrices,
    fixed spec 3-NN over a 6-config portfolio (a model search over 19 training matrices would be noise)."""
    spec = {"kind": "knn", "P": 6, "k": 3}
    out = {}
    for m in mats:
        tr = set(mats) - {m}
        model = selector.fit_spec(ds_g, tr, spec)
        rows = ds_g.samples[ds_g.samples["matrix"] == m]
        for (_, r), c in zip(rows.iterrows(), model.predict(rows)):
            out[(m, int(r["N"]))] = selector.time_of(ds_g, m, int(r["N"]), c)
    return out


def transfer(ctx: C.Ctx, fits: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """fits: {"train-split model": Fitted, "all-matrix model": Fitted}. Returns (cell table, summary)."""
    recs = []
    held = ctx.official_test
    for g, label in X13_GPUS:
        df = C.read_exp(f"X13a_{g}")
        ds_g = selector.build(df, ctx.feats)
        rows = ds_g.samples.reset_index(drop=True)
        mats = sorted(rows["matrix"].unique())
        x13 = C.read_exp(f"X13_{g}")
        pl = C.derive.pooled(x13, "gpu", "warm")
        cus = pl[pl["variant"].str.startswith("cusparse")].groupby(["matrix", "N"])["t"].min()
        fixed_g = selector.best_fixed(ds_g, set(mats))
        # the oracle restricted to the row-split candidates of the Z2 sweep (the 5060 Ti reference's candidate set)
        zrow = {tuple(x) for x in ctx.rds.cand[["cf", "rpb", "vec", "sub", "items"]].drop_duplicates().values.tolist()}
        cg = ds_g.cand
        o_set = cg[[tuple(x) in zrow for x in cg[["cf", "rpb", "vec", "sub", "items"]].values.tolist()]].groupby(["matrix", "N"])["t"].min()
        loc = local_lomo(ds_g, mats)
        for name, fit in fits.items():
            pk = {"auto": fit.model.predict(rows), "selector": fit.row_model.predict(rows),
                  "paper": [selector.clamp(*selector.PAPER_DEFAULT, int(n)) for n in rows["N"]],
                  "fixed_gpu": [selector.clamp(*fixed_g, int(n)) if fixed_g else None for n in rows["N"]]}
            for i, r in rows.iterrows():
                m, n = r["matrix"], int(r["N"])
                rec = {"gpu": label, "model": name, "matrix": m, "N": n, "family": r["family"], "in_test_split": m in held,
                       "t_oracle_gpu": r["t_oracle"], "t_oracle_z2set_gpu": o_set.get((m, n), np.nan), "t_cusparse_gpu": cus.get((m, n), np.nan)}
                for pol, cfgs in pk.items():
                    c = cfgs[i]
                    t = selector.time_of(ds_g, m, n, c) if c is not None else np.nan
                    rec[f"merge_pick_{pol}"] = bool(len(c) > 4 and c[4] > 0) if c is not None else False
                    rec[f"t_{pol}"] = t
                rec["t_local_lomo"] = loc.get((m, n), np.nan)
                # the same model on the 5060 Ti sweep (Z2), scored against the row-split oracle there (X13a has no merge members)
                zc = fit.row_model.predict(ctx.rds.samples[(ctx.rds.samples["matrix"] == m) & (ctx.rds.samples["N"] == n)])
                rec["q_selector_z2_roworacle"] = (ctx.rds.oracle.get((m, n), np.nan) / selector.time_of(ctx.ds, m, n, zc[0])) if zc else np.nan
                recs.append(rec)
    cells = pd.DataFrame(recs)
    for pol in ("auto", "selector", "paper", "fixed_gpu", "local_lomo"):
        cells[f"q_{pol}"] = cells["t_oracle_gpu"] / cells[f"t_{pol}"]
        cells[f"sp_cus_{pol}"] = cells["t_cusparse_gpu"] / cells[f"t_{pol}"]
        cells[f"qz_{pol}"] = np.minimum(cells["t_oracle_z2set_gpu"], cells[f"t_{pol}"]) / cells[f"t_{pol}"]  # vs the Z2 row-split candidate set
    summ = []
    for (gpu, model), g in cells.groupby(["gpu", "model"], sort=False):
        for scope, sel in (("all 20 matrices", g), ("7 held-out matrices (not in training)", g[g["in_test_split"]])):
            auto_row = sel[~sel["merge_pick_auto"]]
            summ.append({"gpu": gpu, "model": model, "scope": scope, "cells": len(sel),
                         "q_selector": C.gm(sel["q_selector"]), "q_selector_z2_candidate_set": C.gm(sel["qz_selector"]),
                         "q_paper_z2_candidate_set": C.gm(sel["qz_paper"]),
                         "oracle_headroom_of_90_vs_z2_set": C.gm(sel["t_oracle_z2set_gpu"] / sel["t_oracle_gpu"]), "q_auto_rowpicks": C.gm(auto_row["q_auto"]),
                         "auto_merge_pick_share": float(sel["merge_pick_auto"].mean()),
                         "q_paper": C.gm(sel["q_paper"]), "q_best_fixed_on_this_gpu": C.gm(sel["q_fixed_gpu"]),
                         "q_selector_trained_here_lomo": C.gm(sel["q_local_lomo"]),
                         "q_selector_on_5060Ti_same_cells": C.gm(sel["q_selector_z2_roworacle"]),
                         "speedup_vs_cusparse_selector": C.gm(sel["sp_cus_selector"]),
                         "speedup_vs_cusparse_paper": C.gm(sel["sp_cus_paper"]),
                         "speedup_vs_cusparse_oracle_row_search": C.gm(sel["t_cusparse_gpu"] / sel["t_oracle_gpu"]),
                         "unmeasured_selector_picks": int((~np.isfinite(sel["t_selector"])).sum())})
    return cells, pd.DataFrame(summ)


def _read_final(exp: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(C.RAW, exp, "gpu_*.csv")))
    cols = ["matrix", "N", "variant", "time_ms_med", "time_ms_cv", "status", "timing_mode", "device", "git_commit", "correct"]
    d = pd.concat([pd.read_csv(f, low_memory=False, usecols=lambda c: c in cols) for f in fs], ignore_index=True)
    d = d[(d["status"] == "ok") & (d["timing_mode"] == "warm")].copy()
    for c in ("time_ms_med", "time_ms_cv", "N"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def final_cells(exp: str, held: set) -> pd.DataFrame:
    """Per (matrix, N) times of the policies and cuSPARSE in one final run (warm; same rule as z1_analysis.cells)."""
    z = _read_final(exp)
    key = ["matrix", "N"]
    t = z.pivot_table(index=key, columns="variant", values="time_ms_med", aggfunc="min")
    cv = z.pivot_table(index=key, columns="variant", values="time_ms_cv", aggfunc="max")
    cus = [c for c in t.columns if c.startswith("cusparse")]
    paper = [c for c in t.columns if c.startswith("crc_") and c.endswith("_rpb8_v1_ldg0_sw0")]
    pol = ["auto", "selector", "rulebook"]
    keep = t[cus].notna().any(axis=1) & t[pol].notna().all(axis=1)
    t, cv = t[keep], cv[keep]
    out = pd.DataFrame(index=t.index)
    out["cus_best"] = t[cus].min(axis=1)
    out["cus_best_cv"] = cv[cus].where(t[cus].eq(out["cus_best"], axis=0)).max(axis=1)
    out["paper"] = t[paper].min(axis=1)
    for p in pol:
        out[p], out[p + "_cv"] = t[p], cv[p]
    out["best4"] = out[["auto", "selector", "rulebook", "paper"]].min(axis=1)
    ours_all = [c for c in t.columns if c.startswith(("crc_", "naive", "auto", "selector", "rulebook", "legacy"))]
    out["best_any_ours"] = t[ours_all].min(axis=1)
    out = out.reset_index()
    out["family"] = out["matrix"].map(C.load.family)
    out["split"] = np.where(out["matrix"].isin(held), "held-out", "in-sample")
    out["wtl"] = [("W" if b / a > 1 + stats.tie_threshold(ca, cb) else "L" if b / a < 1 / (1 + stats.tie_threshold(ca, cb)) else "T")
                  for a, ca, b, cb in zip(out["auto"], out["auto_cv"], out["cus_best"], out["cus_best_cv"])]
    out["exp"] = exp
    return out


def final_summary(held: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    summ, by_n, allcells = [], [], []
    for exp, label in FINAL_RUNS:
        c = final_cells(exp, held)
        z = _read_final(exp)
        dev = "/".join(sorted(z["device"].dropna().unique()))
        allcells.append(c)

        def row(scope, g):
            w = g["wtl"].value_counts()
            return {"exp": exp, "gpu": label, "device": dev, "run": commit_set(exp), "scope": scope, "cells": len(g),
                    "auto_vs_cusparse": C.gm(g["cus_best"] / g["auto"]), "W": int(w.get("W", 0)), "T": int(w.get("T", 0)), "L": int(w.get("L", 0)),
                    "selector_vs_cusparse": C.gm(g["cus_best"] / g["selector"]), "rulebook_vs_cusparse": C.gm(g["cus_best"] / g["rulebook"]),
                    "paper_vs_cusparse": C.gm(g["cus_best"] / g["paper"]),
                    "best_of_4_policies_vs_cusparse": C.gm(g["cus_best"] / g["best4"]),
                    "best_of_4_policies_vs_auto": C.gm(g["auto"] / g["best4"]),
                    "best_measured_ours_vs_auto": C.gm(g["auto"] / g["best_any_ours"]),
                    "cells_where_auto_is_best_of_4": float((g["auto"] <= g["best4"] * 1.0000001).mean())}
        summ.append(row("all 118 matrices", c))
        summ.append(row("27 held-out matrices", c[c["split"] == "held-out"]))
        summ.append(row("real graphs (snap + gnn)", c[c["family"].isin(C.REAL)]))
        for n, g in c.groupby("N"):
            by_n.append({"exp": exp, "gpu": label, "N": int(n), "cells": len(g), "auto_vs_cusparse": C.gm(g["cus_best"] / g["auto"]),
                         "best_of_4_policies_vs_cusparse": C.gm(g["cus_best"] / g["best4"])})
    return pd.DataFrame(summ), pd.DataFrame(by_n), pd.concat(allcells, ignore_index=True)
