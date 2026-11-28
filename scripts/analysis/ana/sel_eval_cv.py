"""S1 / S4: grouped, repeated cross-validation of the SEL2 selector, rulebook and `auto` on the Z2 sweep.

Protocol A (family-grouped): per repeat the SNAP matrices are shuffled (seeded) into three random thirds; the
folds are those three thirds plus one fold per other family (gnn, grid, paper_er, rmat, size). Each fold's
training set is everything else, so a non-SNAP family is left out whole.
Protocol B (official-style): per repeat the held-out set is built like the official 27-matrix split (gnn + rmat
+ one SNAP graph out of every consecutive triple by mean degree) but with a random member of each triple instead
of the middle one; one fit per repeat, so the spread says how lucky the official split was.
Every fit goes through ana.sel_eval_core.Fitted, i.e. selector.choose_model / fit_spec exactly as train_selector.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import selector
from . import sel_eval_core as C
from . import sel_eval_hybrid as H


def folds_a(ctx: C.Ctx, rep: int):
    rng = np.random.default_rng(1000 + rep)
    snap = sorted(m for m, f in ctx.family.items() if f == "snap")
    rng.shuffle(snap)
    out = [(f"snap{i}", set(t)) for i, t in enumerate(np.array_split(snap, 3))]
    for fam in sorted(set(ctx.family.values()) - {"snap"}):
        out.append((fam, {m for m, f in ctx.family.items() if f == fam}))
    return out


def split_b(ctx: C.Ctx, rep: int) -> set:
    rng = np.random.default_rng(2000 + rep)
    s = ctx.samples.drop_duplicates("matrix").set_index("matrix")
    snap = s[s["family"] == "snap"].sort_values("mean_deg").index.tolist()
    test = {m for m, f in ctx.family.items() if f in ("gnn", "rmat")}
    for i in range(len(snap) // 3):
        test.add(snap[3 * i + int(rng.integers(3))])
    return test


def portfolio6(ctx: C.Ctx, train: set) -> list:
    """The 6-configuration portfolio of S3: the selector's own greedy portfolio (selector.portfolio) forced to 6."""
    return selector.portfolio(ctx.ds, train, k=6, min_gain=-1.0)


def run_fold(ctx, protocol, rep, name, test, perm_rng=None, restricted=False, perm_reps=5):
    train = set(ctx.mats) - set(test)
    rows = C.rows_of(ctx, test)
    if restricted:
        with C.three_features():
            fit = C.Fitted(ctx, train, with_rules=False)
            pk = fit.picks(rows)
            sc = C.score_rows(ctx, rows, {"auto3": pk["auto"], "selector3": pk["selector"]})
        perm = None
    else:
        fit = C.Fitted(ctx, train)
        sc = C.score_rows(ctx, rows, fit.picks(rows))
        sc["top4_auto"] = H.encode(H.topk_for_rows(fit.model, rows))
        perm = C.permutation_q(ctx, fit, rows, perm_rng, perm_reps) if perm_rng is not None else None
    sc.insert(0, "fold", name)
    sc.insert(0, "repeat", rep)
    sc.insert(0, "protocol", protocol)
    meta = {"protocol": protocol, "repeat": rep, "fold": name, "n_test_matrices": len(test), "n_train_matrices": len(train),
            "spec": selector.spec_name(fit.spec), "row_spec": selector.spec_name(fit.row_spec),
            "portfolio6": ";".join(selector.cfg_name(c) for c in portfolio6(ctx, train)) if not restricted else "",
            "test_matrices": ";".join(sorted(test))}
    return sc, meta, perm


def run_all(ctx: C.Ctx, repeats: int = 10, log=print):
    cells, metas, perms, cells3 = [], [], [], []
    for rep in range(repeats):
        prng = np.random.default_rng(3000 + rep)
        for name, test in folds_a(ctx, rep):
            sc, meta, perm = run_fold(ctx, "A", rep, name, test, perm_rng=prng)
            cells.append(sc); metas.append(meta)
            perms.append((rep, name, C.rows_of(ctx, test), perm))
            sc3, meta3, _ = run_fold(ctx, "A", rep, name, test, restricted=True)
            cells3.append(sc3); metas.append({**meta3, "protocol": "A3"})
        for name, test in [("official-style", split_b(ctx, rep))]:
            sc, meta, _ = run_fold(ctx, "B", rep, name, test)
            cells.append(sc); metas.append(meta)
            sc3, meta3, _ = run_fold(ctx, "B", rep, name, test, restricted=True)
            cells3.append(sc3); metas.append({**meta3, "protocol": "B3"})
        log(f"  CV repeat {rep + 1}/{repeats} done")
    return pd.concat(cells, ignore_index=True), pd.concat(cells3, ignore_index=True), pd.DataFrame(metas), perms
