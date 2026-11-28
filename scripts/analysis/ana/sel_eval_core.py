"""Selector evaluation (ENG.md S1-S5): shared pieces.

Everything here reuses the code path of scripts/analysis/train_selector.py (ana/selector.py: build, choose_model,
fit_spec, KnnModel, row_view, split) and of train_rules.py (ana/rules.py: RowFit, fit_merge, merge_cells, choose).
Nothing in those modules is changed; the 3-feature ablation patches `selector.make_X` for the duration of a
context manager and restores it.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import derive, load, rules, selector, stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RAW = os.path.join(REPO, "results", "raw")
DATASETS = os.path.join(REPO, "results", "datasets.csv")
HELD_FILE = os.path.join(REPO, "results", "campaign", "final", "sel_train", "test_matrices.txt")
REAL = ("snap", "gnn")
POLICIES = ["auto", "selector", "rulebook", "paper", "fixed"]


def gm(x) -> float:
    return stats.geomean(x)


def read_exp(exp: str) -> pd.DataFrame:
    """One experiment folder through the repo's loader (fp32 sum-SpMM rows, original numbering)."""
    df = load.load_bench(os.path.join(RAW, exp))
    df = df[~df["matrix"].astype(str).str.contains("@", regex=False)]
    return load.fp32_sum(df)


@contextmanager
def three_features():
    """selector.make_X restricted to (log2 mean degree, CoV, log2 N) for the ablation; restored on exit."""
    orig = selector.make_X

    def make_X3(rows):
        return np.column_stack([np.log2(np.maximum(rows["mean_deg"].values, 1e-9)), rows["cov"].values,
                                np.log2(rows["N"].values.astype(float))])
    selector.make_X = make_X3
    try:
        yield
    finally:
        selector.make_X = orig


class Ctx:
    """The Z2 training data and everything fitted from it that does not depend on the fold."""

    def __init__(self):
        self.feats = load.load_features(DATASETS)
        self.z2 = read_exp("Z2")
        self.ds = selector.build(self.z2, self.feats)
        self.rds = selector.row_view(self.ds)
        self.samples = self.ds.samples.reset_index(drop=True)
        self.family = self.samples.drop_duplicates("matrix").set_index("matrix")["family"].to_dict()
        self.mats = sorted(self.family)
        self.official_train, self.official_test = selector.split(self.samples)
        self.rf = rules.RowFit(self.ds)
        self.cells = rules.load_merge_cells(os.path.join(RAW, "Z2", "gpu_*.csv"), DATASETS)
        pl = derive.pooled(self.z2, "gpu", "warm")
        cus = pl[pl["variant"].str.startswith("cusparse")].groupby(["matrix", "N"])["t"].min()
        self.t_cus = {k: v for k, v in cus.items()}
        with open(HELD_FILE) as f:
            self.held_file = set(f.read().split())

    def paper_cfg(self, n):
        return selector.clamp(*selector.PAPER_DEFAULT, int(n))


def rows_of(ctx: Ctx, mats) -> pd.DataFrame:
    return ctx.samples[ctx.samples["matrix"].isin(set(mats))].reset_index(drop=True)


class Fitted:
    """The selectors fitted on one training set of matrices, by the same procedure as train_selector.py:
    spec chosen by leave-one-matrix-out CV on the training matrices, then fit on them."""

    def __init__(self, ctx: Ctx, train: set, spec=None, row_spec=None, with_rules: bool = True):
        self.ctx, self.train = ctx, set(train)
        if spec is None:
            spec, _ = selector.choose_model(ctx.ds, self.train)
        if row_spec is None:
            row_spec, _ = selector.choose_model(ctx.rds, self.train)
        self.spec, self.row_spec = spec, row_spec
        self.model = selector.fit_spec(ctx.ds, self.train, spec)
        self.row_model = selector.fit_spec(ctx.rds, self.train, row_spec)
        self.fixed = selector.best_fixed(ctx.ds, self.train)
        self.rule_p = None
        if with_rules:
            row = ctx.rf.fit(self.train)
            merge = rules.fit_merge(ctx.cells[ctx.cells["matrix"].isin(self.train)])
            self.rule_p = {**row, **merge}

    def rulebook_cfgs(self, rows: pd.DataFrame) -> list:
        out = []
        for r in rows.itertuples():
            c = rules.choose(self.rule_p, r.mean_deg, r.cov, r.K, int(r.N))
            out.append((*c["merge"], rules.MERGE_CHUNK) if c["decomp"] == 2 else (*c["row"], 0))
        return out

    def picks(self, rows: pd.DataFrame) -> dict:
        ctx = self.ctx
        d = {"auto": self.model.predict(rows), "selector": self.row_model.predict(rows),
             "paper": [(*ctx.paper_cfg(n), 0) for n in rows["N"]],
             "fixed": [(*selector.clamp(*self.fixed, int(n)), 0) if self.fixed else None for n in rows["N"]]}
        if self.rule_p is not None:
            d["rulebook"] = self.rulebook_cfgs(rows)
        return d


def score_rows(ctx: Ctx, rows: pd.DataFrame, picks: dict) -> pd.DataFrame:
    """One record per (matrix, N): the pick and q = t_oracle / t (Z2 times) of every policy. A pick the sweep
    never measured has q = NaN (excluded from geomeans); the rulebook is charged rules.MISS_Q instead, the
    repo's own convention for it (train_rules.py)."""
    out = rows[["matrix", "N", "family", "t_oracle"]].copy()
    for pol, cfgs in picks.items():
        t = np.array([selector.time_of(ctx.ds, m, int(n), c) if c is not None else np.nan
                      for m, n, c in zip(rows["matrix"], rows["N"], cfgs)], dtype=float)
        out[f"cfg_{pol}"] = [selector.cfg_name(c) if c is not None else "" for c in cfgs]
        out[f"t_{pol}"] = t
        out[f"unmeasured_{pol}"] = ~np.isfinite(t)
        q = out["t_oracle"].values / t
        if pol == "rulebook":
            q = np.where(np.isfinite(q), q, rules.MISS_Q)
        out[f"q_{pol}"] = q
    out["t_cusparse"] = [ctx.t_cus.get((m, int(n)), np.nan) for m, n in zip(rows["matrix"], rows["N"])]
    out["q_cusparse"] = out["t_oracle"] / out["t_cusparse"]
    for pol in picks:
        out[f"sp_cus_{pol}"] = out["t_cusparse"] / out[f"t_{pol}"]
    return out


def permutation_q(ctx: Ctx, fit: Fitted, rows: pd.DataFrame, rng: np.random.Generator, reps: int = 5) -> dict:
    """q of `auto` on the test rows with one feature column shuffled across those rows (the training model,
    N for availability and the clamp, and the other columns are untouched). Returns {(feature, rep): q array}
    and {"base": q array}."""
    m = fit.model
    X = (selector.make_X(rows) - m.mu) / m.sd
    ns = rows["N"].values.astype(int)
    to, mats = rows["t_oracle"].values, rows["matrix"].values

    def q_of(Xp):
        cfgs = [m.vote(x, int(n)) for x, n in zip(Xp, ns)]
        t = np.array([selector.time_of(ctx.ds, a, int(n), c) for a, n, c in zip(mats, ns, cfgs)], dtype=float)
        return to / t
    out = {"base": q_of(X)}
    for j, name in enumerate(selector.FEATURES):
        for r in range(reps):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(len(X)), j]
            out[(name, r)] = q_of(Xp)
    return out
