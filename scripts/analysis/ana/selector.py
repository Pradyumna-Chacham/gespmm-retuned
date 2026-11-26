"""Learned kernel-configuration selector (experiment X10, decision log D-093..).

Given cheap matrix features and N, predict the (CF, RPB, VEC) of our crc kernel (SEL2: and, from the
Z2 sweep, whether to run it as merge path: a config is (cf, rpb, vec, sub, items), items > 0 = merge path
with that requested segment size, 0 = row split). Trained on the
autotune sweep (X2), exported as plain C++ (include/selector_generated.hpp) and scored by how close
the chosen configuration's measured time is to the best measured one (the oracle).
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from . import derive, stats

FEATURES = ["log2_deg", "cov", "log2_N", "frac_lt32", "log2_M"]
FEATURE_EXPR = {  # C++ expressions over (const Features& f, int N); must match make_X below
    "log2_deg": "std::log2(std::max(f.mean_deg, 1e-9))",
    "cov": "f.cov",
    "log2_N": "std::log2(double(N))",
    "frac_lt32": "f.frac_lt32",
    "log2_M": "std::log2(double(std::max(f.M, 1)))",
}
NEAR = 0.02          # configs within 2% of the best count as near-optimal (about the noise band)
PAPER_DEFAULT = (2, 8, 1, 32)
# (CF, RPB, VEC, SUB): SUB = lanes per row, 32 or (sub-warp mapping, I-13, N <= 32 only) 16 / 8
# `_mpI` = merge path with requested segment size I (not `_mpf` / `_mpa`: fix-up / atomic merge variants)
CFG_RE = re.compile(r"crc_cf(\d+)_rpb(\d+)_v(\d+)_ldg1_sw0(?:_sub(\d+))?(?:_mp(\d+))?$")
N_EDGES = (16, 32, 64, 128, 256)  # availability buckets: N <= 16, 32, 64, 128, 256, > 256
N_BUCKETS = len(N_EDGES) + 1


def n_bucket(n: int) -> int:
    return sum(int(n) > e for e in N_EDGES)


def clampc(c, n: int) -> tuple:
    """clamp() for a config tuple (cf, rpb, vec, sub[, items]), returning (cf, rpb, vec, sub, items).
    Merge members (items > 0) are not clamped: their SUB is valid at every N where they were measured."""
    items = int(c[4]) if len(c) > 4 else 0
    sub = int(c[3]) if len(c) > 3 else 32
    if items > 0:
        return (int(c[0]), int(c[1]), int(c[2]), sub, items)
    return (*clamp(int(c[0]), int(c[1]), int(c[2]), sub, n), 0)


def clamp(cf: int, rpb: int, vec: int, sub: int, n: int) -> tuple[int, int, int, int]:
    """Same rule as the C++ header: sub-warp only for N <= 32 (and CF, VEC <= 2 there); never
    wider than N; VEC must divide N."""
    if n > 32:
        sub = 32
    if sub != 32:
        cf, vec = min(cf, 2), min(vec, 2)
    while sub * cf * vec > n and (cf > 1 or vec > 1):
        if vec > 1:
            vec //= 2
        else:
            cf //= 2
    if n % vec:
        vec = 1
    return cf, rpb, vec, sub


def cfg_name(c) -> str:
    return (f"crc_cf{c[0]}_rpb{c[1]}_v{c[2]}_ldg1_sw0" + (f"_sub{c[3]}" if len(c) > 3 and c[3] != 32 else "")
            + (f"_mp{c[4]}" if len(c) > 4 and c[4] > 0 else ""))


def candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Measured time of every autotune candidate: one row per (matrix, N, cf, rpb, vec, sub, items)."""
    g = derive.pooled(df, "gpu", "warm")
    g = g[g["variant"].str.match(CFG_RE)].copy()
    m = g["variant"].str.extract(CFG_RE)
    g["cf"], g["rpb"], g["vec"] = m[0].astype(int), m[1].astype(int), m[2].astype(int)
    g["sub"] = m[3].fillna(32).astype(int)
    g["items"] = m[4].fillna(0).astype(int)  # from the label, never the `chunk` column (the carry budget raises it)
    return g[["matrix", "N", "cf", "rpb", "vec", "sub", "items", "t"]]


def make_X(rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.log2(np.maximum(rows["mean_deg"].values, 1e-9)), rows["cov"].values, np.log2(rows["N"].values.astype(float)),
        rows["frac_lt32"].values, np.log2(np.maximum(rows["M"].values, 1).astype(float))])


@dataclass
class Dataset:
    samples: pd.DataFrame      # one row per (matrix, N): features, oracle time, label
    cand: pd.DataFrame         # all candidate timings
    tmap: dict                 # (matrix, N, cf, rpb, vec, sub, items) -> time, for O(1) lookups
    oracle: dict               # (matrix, N) -> best candidate time


def build(df: pd.DataFrame, feats: pd.DataFrame) -> Dataset:
    cand = candidates(df)
    best = cand.groupby(["matrix", "N"])["t"].min().rename("t_oracle")
    cand = cand.join(best, on=["matrix", "N"])
    cand["near"] = cand["t"] <= cand["t_oracle"] * (1 + NEAR)
    s = best.reset_index().join(feats[["mean_deg", "cov", "frac_lt32", "M", "K", "family"]], on="matrix")
    tmap = {(m, int(n), int(a), int(b), int(c), int(d), int(e)): t for m, n, a, b, c, d, e, t in
            cand[["matrix", "N", "cf", "rpb", "vec", "sub", "items", "t"]].itertuples(index=False)}
    return Dataset(s.dropna(subset=["mean_deg"]), cand, tmap, {(m, int(n)): t for (m, n), t in best.items()})


def row_view(ds: Dataset) -> Dataset:
    """The row-split-only view of a dataset: candidates with items == 0, and the oracle = best row-split time
    per (matrix, N). The dedicated row model (`row_only` callers) is chosen and fitted on this view."""
    cand = ds.cand[ds.cand["items"] == 0].drop(columns=["t_oracle", "near"], errors="ignore")
    best = cand.groupby(["matrix", "N"])["t"].min().rename("t_oracle")
    cand = cand.join(best, on=["matrix", "N"])
    cand["near"] = cand["t"] <= cand["t_oracle"] * (1 + NEAR)
    s = ds.samples.drop(columns=["t_oracle"]).join(best, on=["matrix", "N"]).dropna(subset=["t_oracle"])
    tmap = {k: t for k, t in ds.tmap.items() if k[6] == 0}
    return Dataset(s.reset_index(drop=True), cand, tmap, {(m, int(n)): t for (m, n), t in best.items()})


def split(samples: pd.DataFrame) -> tuple[set, set]:
    """Held-out split by matrix: test = GNN + R-MAT + every third SNAP graph by mean degree."""
    mats = samples.drop_duplicates("matrix").set_index("matrix")
    snap = mats[mats["family"] == "snap"].sort_values("mean_deg").index.tolist()
    test = set(mats[mats["family"].isin(["gnn", "rmat"])].index) | set(snap[1::3])
    return set(mats.index) - test, test


def _tm(ds: Dataset):
    """(configs, sample index, T): T[i, j] = measured time of config j (clamped to the sample's N) on sample i,
    NaN if unmeasured. Built once per dataset; the portfolio greedy and the Q matrices read it."""
    if getattr(ds, "_tm_cache", None) is None:
        configs = [tuple(int(v) for v in x) for x in ds.cand[["cf", "rpb", "vec", "sub", "items"]].drop_duplicates().values]
        keys = list(ds.oracle)
        T = np.full((len(keys), len(configs)), np.nan)
        for i, (m, n) in enumerate(keys):
            for j, c in enumerate(configs):
                T[i, j] = time_of(ds, m, n, clampc(c, n))
        ds._tm_cache = (configs, {k: i for i, k in enumerate(keys)}, T)
    return ds._tm_cache


def portfolio(ds: Dataset, train_mats: set, k: int = 4, min_gain: float = 0.005, seed: tuple | None = PAPER_DEFAULT) -> list:
    """Greedy algorithm portfolio: the k configs whose per-sample best comes closest to the oracle
    on the training matrices (geomean of t_oracle / t_best_in_portfolio). Configs are
    (cf, rpb, vec, sub, items); merge configs compete with the row splits on equal terms. The greedy
    sequence does not depend on k (k only stops it), so a smaller portfolio is a prefix of a larger one."""
    configs, index, T = _tm(ds)
    keys = [key for key in ds.oracle if key[0] in train_mats]
    rows = np.array([index[key] for key in keys], dtype=int)
    orc = np.array([ds.oracle[key] for key in keys])
    Tm = np.where(np.isfinite(T[rows]), T[rows], np.inf)
    chosen, cur = [], np.full(len(rows), np.inf)
    if seed is not None:  # start from the paper's configuration so the model can always fall back to it
        chosen = [(*seed[:4], 0)]  # (not clamped: the clamp to each sample's N happens at lookup)
        cur = np.array([time_of(ds, m, n, clampc(seed, n)) for m, n in keys], dtype=float)
        cur = np.where(np.isfinite(cur), cur, np.inf)

    def score(best):
        # a sample no member measures counts as q = 0.05 (identical on a complete grid; on a sparse one it stops a
        # config measured on a few cells from winning on those cells alone)
        return float(np.exp(np.log(np.where(np.isfinite(best), orc / best, 0.05)).mean())) if len(best) else -np.inf

    base = score(cur) if chosen else 0.0
    for _ in range(k - len(chosen)):
        best_sc, best_j, best_nb = -np.inf, None, None
        for j, cfg in enumerate(configs):
            if cfg in chosen:
                continue
            nb = np.minimum(cur, Tm[:, j])
            sc = score(nb)
            if sc > best_sc:
                best_sc, best_j, best_nb = sc, j, nb
        if best_j is None:
            break
        if chosen and best_sc - base < min_gain:
            break
        chosen.append(configs[best_j])
        cur, base = best_nb, best_sc
    return chosen


def labels_portfolio(ds: Dataset, train_mats: set, port: list) -> pd.Series:
    """Label = the portfolio member that is fastest for this sample."""
    out = {}
    for (m, n) in ds.cand[ds.cand["matrix"].isin(train_mats)].groupby(["matrix", "N"]).size().index:
        times = [(time_of(ds, m, int(n), clampc(c, int(n))), c) for c in port]
        times = [x for x in times if np.isfinite(x[0])]
        if times:
            out[(m, n)] = cfg_name(min(times)[1])
    return pd.Series(out)


def labels(ds: Dataset, train_mats: set) -> pd.Series:
    """Canonical label per training sample: among its near-optimal configs, the one that is
    near-optimal most often across the training set (reduces label noise from ties)."""
    c = ds.cand[ds.cand["matrix"].isin(train_mats)]
    popularity = c[c["near"]].groupby(["cf", "rpb", "vec", "sub", "items"]).size()
    out = {}
    for key, g in c[c["near"]].groupby(["matrix", "N"]):
        opts = [tuple(x) for x in g[["cf", "rpb", "vec", "sub", "items"]].values]
        out[key] = cfg_name(max(opts, key=lambda o: (popularity.get(o, 0), -o[0], -o[2])))
    return pd.Series(out)


def time_of(ds: Dataset, matrix: str, n: int, cfg) -> float:
    sub = int(cfg[3]) if len(cfg) > 3 else 32
    items = int(cfg[4]) if len(cfg) > 4 else 0
    return ds.tmap.get((matrix, int(n), int(cfg[0]), int(cfg[1]), int(cfg[2]), sub, items), np.nan)


def fit(ds: Dataset, train_mats: set, depth: int = 3, method: str = "portfolio", weighted: bool = False,
        P: int = 4, port: list | None = None):
    if method == "portfolio" and port is None:
        port = portfolio(ds, train_mats, k=P)
    y = labels_portfolio(ds, train_mats, port) if method == "portfolio" else labels(ds, train_mats)
    tr = ds.samples[ds.samples["matrix"].isin(train_mats)].copy()
    tr["label"] = [y.get((m, n)) for m, n in zip(tr["matrix"], tr["N"])]
    tr = tr.dropna(subset=["label"])
    w = None
    if weighted and port:  # cost-sensitive: weight = log(worst / best time among portfolio members)
        w = []
        for m, n in zip(tr["matrix"], tr["N"]):
            ts = [time_of(ds, m, int(n), clampc(c, int(n))) for c in port]
            ts = [t for t in ts if np.isfinite(t)]
            w.append(np.log(max(ts) / min(ts)) + 1e-3 if ts else 1e-3)
        w = np.asarray(w)
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=3, random_state=0)
    clf.fit(make_X(tr), tr["label"].values, sample_weight=w)
    return clf, tr


def predict(clf, rows: pd.DataFrame) -> list[tuple[int, int, int]]:
    out = []
    for lab, n in zip(clf.predict(make_X(rows)), rows["N"].values):
        m = CFG_RE.match(lab)
        out.append(clampc((int(m[1]), int(m[2]), int(m[3]), int(m[4] or 32), int(m[5] or 0)), int(n)))
    return out


def best_fixed(ds: Dataset, train_mats: set):
    """The single row-split configuration with the best geomean regret on the training matrices."""
    c = ds.cand[ds.cand["matrix"].isin(train_mats) & (ds.cand["items"] == 0)]
    samples = c.groupby(["matrix", "N"]).size().index
    best, best_score = None, np.inf
    for cfg, g in c.groupby(["cf", "rpb", "vec", "sub"]):
        reg = []
        for m, n in samples:
            t = time_of(ds, m, n, clamp(*cfg, n))
            reg.append(t / ds.oracle[(m, int(n))] if np.isfinite(t) else np.nan)
        reg = np.array(reg)
        if np.isfinite(reg).mean() < 0.9:
            continue
        score = stats.geomean(reg[np.isfinite(reg)])
        if score < best_score:
            best, best_score = cfg, score
    return best


def choose_depth(ds: Dataset, train_mats: set, depths=(2, 3, 4), method: str = "portfolio") -> tuple[int, dict]:
    """Pick the tree depth by leave-one-matrix-out CV on the training matrices only."""
    scores = {}
    for d in depths:
        q = []
        for m in sorted(train_mats):
            clf, _ = fit(ds, train_mats - {m}, d, method)
            rows = ds.samples[ds.samples["matrix"] == m]
            for (_, r), cfg in zip(rows.iterrows(), predict(clf, rows)):
                t = time_of(ds, m, int(r["N"]), cfg)
                q.append(r["t_oracle"] / t if np.isfinite(t) else np.nan)
        scores[d] = stats.geomean([x for x in q if np.isfinite(x)])
    return max(scores, key=scores.get), scores


def ceiling(ds: Dataset, mats: set, port: list) -> float:
    """Geomean t_oracle / t_best_in_portfolio: the score of a perfect chooser."""
    q = []
    for m, n in zip(ds.samples["matrix"], ds.samples["N"]):
        if m in mats:
            ts = [time_of(ds, m, int(n), clampc(c, int(n))) for c in port]
            ts = [t for t in ts if np.isfinite(t)]
            if ts:
                q.append(ds.oracle[(m, int(n))] / min(ts))
    return stats.geomean(q)


L2_BYTES = 32 * 2**20
KNN_K = 5


@dataclass
class KnnModel:
    """k nearest neighbours over a config portfolio (decision log D-150; SEL2: members may be merge-path
    configs). The k training samples closest in standardized feature space vote with their measured
    quality q = t_oracle / t of each portfolio member; the member with the best geomean q wins (the first,
    on a tie). Only members available at the query's N bucket vote (avail), and row_only restricts the vote
    to row-split members. Everything predict() needs is stored here, so the C++ export (to_cpp) can
    reproduce it exactly."""
    port: list           # (cf, rpb, vec, sub, items) members
    k: int
    mu: np.ndarray
    sd: np.ndarray
    X: np.ndarray        # standardized training features, one row per training sample
    Q: np.ndarray        # Q[i, j] = q of portfolio member j on training sample i (nan if unmeasured)
    names: list          # training sample labels "matrix@N", for the header's comments
    avail: np.ndarray = None  # avail[j, b]: member j was measured ok at an N of bucket b on some training matrix

    def vote(self, x: np.ndarray, n: int, row_only: bool = False) -> tuple:
        idx = np.argsort(((self.X - x) ** 2).sum(axis=1), kind="stable")[: self.k]  # stable: ties by training order
        b = n_bucket(n)

        def best_of(allowed):
            best, best_q = None, -np.inf
            for j, c in enumerate(self.port):
                if not allowed(j):
                    continue
                q = self.Q[idx, j]
                q = q[np.isfinite(q) & (q > 0)]
                if len(q):
                    g = float(np.exp(np.log(q).sum() / len(q)))
                    if g > best_q:
                        best, best_q = c, g
            return best

        best = best_of(lambda j: self.avail[j, b] and not (row_only and self.port[j][4] > 0))
        if best is None:  # nothing available at this N: the best-voted row-split member, availability aside
            best = best_of(lambda j: self.port[j][4] == 0)
        return clampc(best or PAPER_DEFAULT, n)

    def predict(self, rows: pd.DataFrame, row_only: bool = False) -> list:
        return [self.vote(x, int(n), row_only) for x, n in zip((make_X(rows) - self.mu) / self.sd, rows["N"].values)]


def fit_knn(ds: Dataset, train_mats: set, port: list, k: int = KNN_K) -> KnnModel:
    tr = ds.samples[ds.samples["matrix"].isin(train_mats)]
    X = make_X(tr)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    port = [tuple(c) if len(c) > 4 else (*c, 0) for c in port]
    Q = np.full((len(tr), len(port)), np.nan)
    for i, (m, n, to) in enumerate(zip(tr["matrix"].values, tr["N"].values, tr["t_oracle"].values)):
        for j, c in enumerate(port):
            t = time_of(ds, m, int(n), clampc(c, int(n)))
            Q[i, j] = to / t if np.isfinite(t) else np.nan
    bucket = np.array([n_bucket(int(n)) for n in tr["N"].values])
    avail = np.zeros((len(port), N_BUCKETS), dtype=bool)
    for b in range(N_BUCKETS):
        avail[:, b] = np.isfinite(Q[bucket == b]).any(axis=0) if (bucket == b).any() else False
    return KnnModel(list(port), int(k), mu, sd, (X - mu) / sd, Q, [f"{m}@{int(n)}" for m, n in zip(tr["matrix"], tr["N"])], avail)


def knn_choose(ds: Dataset, train_mats: set, port: list, rows: pd.DataFrame, k: int = KNN_K) -> list:
    """k-nearest-neighbour baseline (KnnModel fitted on train_mats, then applied to rows)."""
    return fit_knn(ds, train_mats, port, k).predict(rows)


@dataclass
class TreeModel:
    clf: DecisionTreeClassifier
    port: list

    def predict(self, rows: pd.DataFrame) -> list:
        return predict(self.clf, rows)


# Candidate selector models, compared by leave-one-matrix-out CV on the training matrices (D-150).
# SEL2: kNN only (the trees' C++ export has no merge members or row_only; TreeModel / fit(...) remain for old callers).
MODEL_SPECS = [{"kind": "knn", "P": P, "k": k} for P in (4, 6, 8, 10) for k in (1, 3, 5, 9)]


def spec_name(spec: dict) -> str:
    if spec["kind"] == "knn":
        return f"{spec['k']}-NN over a portfolio of up to {spec['P']} configs"
    return f"tree depth {spec['depth']}{' (cost-weighted)' if spec.get('weighted') else ''} over a portfolio of up to {spec['P']} configs"


def fit_spec(ds: Dataset, train_mats: set, spec: dict, full_port: list | None = None):
    """full_port: the greedy portfolio of the largest P over these same train_mats (a prefix of it is the
    portfolio of a smaller P), so a CV fold computes the greedy once for all its specs."""
    port = full_port[: spec["P"]] if full_port is not None else portfolio(ds, train_mats, k=spec["P"])
    if spec["kind"] == "knn":
        return fit_knn(ds, train_mats, port, spec["k"])
    clf, _ = fit(ds, train_mats, spec["depth"], "portfolio", spec.get("weighted", False), port=port)
    return TreeModel(clf, port)


_POOL_DS = None


def _fold(args):
    """One leave-one-matrix-out fold: [q per sample of matrix m] for each spec."""
    specs, train_mats, m = args
    rows = _POOL_DS.samples[_POOL_DS.samples["matrix"] == m]
    tm = set(train_mats) - {m}
    full = portfolio(_POOL_DS, tm, k=max(sp["P"] for sp in specs))
    out = []
    for spec in specs:
        model = fit_spec(_POOL_DS, tm, spec, full)
        out.append([r["t_oracle"] / time_of(_POOL_DS, m, int(r["N"]), c) for (_, r), c in zip(rows.iterrows(), model.predict(rows))])
    return out


def lomo_scores(ds: Dataset, train_mats: set, specs: list) -> list:
    """Leave-one-matrix-out geomean q for each spec, over train_mats only (forked worker pool)."""
    import multiprocessing as mp
    import os
    global _POOL_DS
    _POOL_DS = ds
    _tm(ds)  # build the time matrix before forking
    jobs = [(specs, sorted(train_mats), m) for m in sorted(train_mats)]
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
            res = pool.map(_fold, jobs, chunksize=2)
    except (ValueError, OSError):  # no fork on this platform: run serially
        res = [_fold(j) for j in jobs]
    return [stats.geomean([x for r in res for x in r[i] if np.isfinite(x)]) for i in range(len(specs))]


def choose_model(ds: Dataset, train_mats: set, specs: list | None = None) -> tuple[dict, list]:
    specs = specs or MODEL_SPECS
    scores = lomo_scores(ds, train_mats, specs)
    best = int(np.nanargmax(scores))
    return specs[best], list(zip(specs, scores))


def model_rule(K: int, n: int, l2: float = L2_BYTES, rpb: int = 8) -> tuple[int, int, int]:
    """No learning: the analytical traffic model (ana/model.py, F23) says coarsening removes A
    re-reads but widens the live B column slice (K x 32 CF VEC floats). Take the widest VEC, then
    CF, whose slice fits in half the L2 (A, C and other blocks share it)."""
    fits = [(cf, vec) for cf in (1, 2, 4, 8) for vec in (1, 2, 4)
            if 32 * cf * vec <= n and K * 32 * cf * vec * 4 <= l2 / 2]
    cf, vec = max(fits, key=lambda c: (c[0] * c[1], c[1]), default=(1, 1))
    return clamp(cf, rpb, vec, 32, n)


def evaluate(ds: Dataset, df: pd.DataFrame, spec: dict | None = None) -> dict:
    """Held-out and leave-one-matrix-out scores, as t_oracle / t_chosen (1 = perfect). The deployed
    model (tree or kNN, and its portfolio size) is chosen by leave-one-matrix-out CV on the training
    matrices only; the held-out matrices are scored once, with the chosen model (D-150)."""
    train, test = split(ds.samples)
    cv_scores = []
    if spec is None:
        spec, cv_scores = choose_model(ds, train)
    model = fit_spec(ds, train, spec)
    rds = row_view(ds)  # dedicated row-split model: own selection, own portfolio, row-split oracle
    row_spec, row_cv = choose_model(rds, train)
    row_model = fit_spec(rds, train, row_spec)
    fixed = best_fixed(ds, train)
    port = portfolio(ds, train)  # the 4-config portfolio of the fixed 5-NN baseline
    gt = derive.gpu_table(df).set_index(["matrix", "N"])
    csb = gt["t_cusparse_best"] if "t_cusparse_best" in gt else pd.Series(dtype=float)  # absent without X1/X4 rows
    pl = derive.pooled(df, "gpu", "warm")
    auto_old = pl[pl["variant"] == "auto"].groupby(["matrix", "N"])["t"].median()  # the deployed `auto` of the sweep's build
    sel_old = pl[pl["variant"] == "selector"].groupby(["matrix", "N"])["t"].median()  # the sweep's own `selector` rows
    rows = []
    te = ds.samples[ds.samples["matrix"].isin(test)]
    knn = knn_choose(ds, set(train), port or [PAPER_DEFAULT], te)
    row_cfgs = row_model.predict(te)
    for (_, r), cfg, kc, rc in zip(te.iterrows(), model.predict(te), knn, row_cfgs):
        m, n, to = r["matrix"], int(r["N"]), r["t_oracle"]
        mr = model_rule(int(r["K"]), n) if "K" in r and np.isfinite(r["K"]) else clamp(*PAPER_DEFAULT, n)
        rec = {"matrix": m, "N": n, "family": r["family"], "chosen": cfg_name(cfg), "t_oracle": to,
               "t_selector": time_of(ds, m, n, cfg), "t_paper": time_of(ds, m, n, clamp(*PAPER_DEFAULT, n)),
               "t_fixed": time_of(ds, m, n, clamp(*fixed, n)) if fixed else np.nan,
               "t_knn": time_of(ds, m, n, kc), "t_model": time_of(ds, m, n, mr), "model_cfg": cfg_name(mr),
               "t_cusparse_best": csb.get((m, n), np.nan), "t_selector_row": time_of(ds, m, n, rc),
               "t_auto_old": auto_old.get((m, n), np.nan), "chosen_row": cfg_name(rc),
               "t_oracle_row": rds.oracle.get((m, n), np.nan), "t_selector_old": sel_old.get((m, n), np.nan)}
        rows.append(rec)
    held = pd.DataFrame(rows)
    held["speedup_cusparse"] = held["t_cusparse_best"] / held["t_selector"]          # deployable `auto` vs best cuSPARSE
    held["speedup_cusparse_auto_old"] = held["t_cusparse_best"] / held["t_auto_old"]  # the old `auto` rows, same cells
    for k in ("selector", "selector_row", "selector_old", "auto_old", "paper", "fixed", "knn", "model", "cusparse_best"):
        held[f"q_{k}"] = held["t_oracle"] / held[f"t_{k}"]
    for k in ("selector_row", "selector_old"):  # the same cells against the row-split oracle
        held[f"qr_{k}"] = held["t_oracle_row"] / held[f"t_{k}"]
    # leave-one-matrix-out cross-validation over every matrix, with the chosen spec
    global _POOL_DS
    _POOL_DS = ds
    mats = sorted(ds.samples["matrix"].unique())
    lomo = []
    for m in mats:
        rows_m = ds.samples[ds.samples["matrix"] == m]
        for (_, r), q in zip(rows_m.iterrows(), _fold(([spec], mats, m))[0]):
            lomo.append({"matrix": m, "N": int(r["N"]), "family": r["family"], "q_selector": q})
    lomo = pd.DataFrame(lomo)
    is_tree = isinstance(model, TreeModel)
    return {"model": model, "spec": spec, "cv_scores": cv_scores, "clf": model.clf if is_tree else None,
            "train": sorted(train), "test": sorted(test), "held": held, "lomo": lomo, "fixed": fixed,
            "row_model": row_model, "row_spec": row_spec, "row_cv_scores": row_cv, "row_ds": rds,
            "importance": dict(zip(FEATURES, model.clf.feature_importances_)) if is_tree else {},
            "tree_text": export_text(model.clf, feature_names=FEATURES) if is_tree else "",
            "n_train": int(ds.samples["matrix"].isin(train).sum()), "portfolio": model.port,
            "ceiling_test": ceiling(ds, test, model.port)}


# ------------------------------------------------------------------ C++ export
def _tree_body(clf) -> str:
    t = clf.tree_
    lines = []

    def node(i, ind):
        pad = "  " * ind
        if t.children_left[i] == -1:
            lab = clf.classes_[int(np.argmax(t.value[i][0]))]
            m = CFG_RE.match(lab)
            lines.append(f"{pad}return clamp_config({{{m[1]}, {m[2]}, {m[3]}, {m[4] or 32}, {m[5] or 0}}}, N);  // {lab}, {int(t.n_node_samples[i])} samples")
            return
        feat = FEATURES[t.feature[i]]
        lines.append(f"{pad}if ({feat} <= {float(t.threshold[i])!r}) {{")
        node(t.children_left[i], ind + 1)
        lines.append(f"{pad}}} else {{")
        node(t.children_right[i], ind + 1)
        lines.append(f"{pad}}}")

    node(0, 2)
    return "\n".join(lines)


def _knn_tables(m: KnnModel, ns: str = "knn") -> str:
    """The kNN's data as constexpr tables. Doubles are written with repr, which round-trips exactly,
    so C++ computes the same standardized features and distances as KnnModel.predict."""
    f = lambda v: repr(float(v))  # noqa: E731
    port = ", ".join(f"{{{c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}}}" for c in m.port)
    avail = ", ".join(str(sum(1 << b for b in range(N_BUCKETS) if m.avail[j, b])) for j in range(len(m.port)))
    X = ",\n".join(f"    {{{', '.join(f(v) for v in row)}}}" for row in m.X)
    Q = "\n".join(f"    {{{', '.join(f(v) if np.isfinite(v) else '-1.0' for v in row)}}},  // {nm}" for row, nm in zip(m.Q, m.names))
    return f"""namespace {ns} {{
inline constexpr int kK = {m.k};          // neighbours
inline constexpr int kP = {len(m.port)};          // portfolio members
inline constexpr int kN = {len(m.X)};        // training samples (matrix, N)
inline constexpr SelectedConfig kPort[kP] = {{{port}}};  // (cf, rpb, vec, sub, items); items > 0 = merge path
// per member, a 6-bit mask over the N buckets <= 16, <= 32, <= 64, <= 128, <= 256, > 256 (bit 0 = first): set when the
// member was measured ok at such an N on some training matrix. The vote only counts members available at the query's N.
inline constexpr unsigned kAvail[kP] = {{{avail}}};
inline constexpr double kMu[{len(FEATURES)}] = {{{', '.join(f(v) for v in m.mu)}}};
inline constexpr double kSd[{len(FEATURES)}] = {{{', '.join(f(v) for v in m.sd)}}};
// standardized features ({', '.join(FEATURES)}) of each training sample
inline constexpr double kX[kN][{len(FEATURES)}] = {{
{X}
}};
// q = t_oracle / t of each portfolio member on each training sample (-1 = not measured)
inline constexpr double kQ[kN][kP] = {{
{Q}
}};
{_KNN_VOTE}}}  // namespace {ns}
"""


_KNN_BODY = """  const double raw[] = {log2_deg, cov, log2_N, frac_lt32, log2_M};
  double x[sizeof raw / sizeof raw[0]];
  for (unsigned j = 0; j < sizeof raw / sizeof raw[0]; ++j) x[j] = (raw[j] - knn::kMu[j]) / knn::kSd[j];
  // the kK nearest training samples; on equal distance the earlier sample wins (numpy's stable argsort)
  int idx[knn::kK];
  double dist[knn::kK];
  int n = 0;
  for (int i = 0; i < knn::kN; ++i) {
    double d = 0.0;
    for (unsigned j = 0; j < sizeof raw / sizeof raw[0]; ++j) {
      const double t = knn::kX[i][j] - x[j];
      d += t * t;
    }
    if (n < knn::kK || d < dist[n - 1]) {
      int p = n < knn::kK ? n++ : knn::kK - 1;
      while (p > 0 && dist[p - 1] > d) {
        dist[p] = dist[p - 1];
        idx[p] = idx[p - 1];
        --p;
      }
      dist[p] = d;
      idx[p] = i;
    }
  }
  // the portfolio member with the best geomean q over those neighbours (the first, on a tie), among the members
  // available at this N (and, for row_only, without merge path); if none qualifies, the best-voted row-split member
  const int bucket = (N > 16) + (N > 32) + (N > 64) + (N > 128) + (N > 256);
  int pick = knn::vote(idx, n, bucket, true, row_only);
  if (pick < 0) pick = knn::vote(idx, n, bucket, false, true);
  const SelectedConfig best = pick >= 0 ? knn::kPort[pick] : SelectedConfig{2, 8, 1, 32};  // the paper's configuration
  return clamp_config(best, N);"""

_KNN_VOTE = """
// index of the portfolio member with the best geomean q over the neighbours idx[0..n); -1 if none has a measurement
inline int vote(const int* idx, int n, int bucket, bool use_mask, bool row_only) {
  int best = -1;
  double best_q = -1.0;
  for (int c = 0; c < kP; ++c) {
    if (row_only && kPort[c].items > 0) continue;
    if (use_mask && !((kAvail[c] >> bucket) & 1u)) continue;
    double s = 0.0;
    int cnt = 0;
    for (int a = 0; a < n; ++a) {
      const double q = kQ[idx[a]][c];
      if (q > 0.0) {
        s += std::log(q);
        ++cnt;
      }
    }
    if (cnt > 0) {
      const double g = std::exp(s / cnt);
      if (g > best_q) {
        best_q = g;
        best = c;
      }
    }
  }
  return best;
}
"""


def to_cpp(mdl, meta: dict, trained_on: list | None = None, model: str = "all", row_mdl=None) -> str:
    is_tree = isinstance(mdl, TreeModel)
    decl = "\n".join(f"  const double {k} = {v};" for k, v in FEATURE_EXPR.items())
    info = "\n".join(f"//   {k}: {v}" for k, v in meta.items())
    if is_tree:
        what = (f"Decision tree (depth <= {mdl.clf.get_depth()}, {mdl.clf.get_n_leaves()} leaves) that picks our crc kernel's\n"
                "// (CF, RPB, VEC, SUB) from cheap matrix features.")
        tables, body = "", "  (void)log2_deg; (void)cov; (void)log2_N; (void)frac_lt32; (void)log2_M; (void)row_only;\n" + _tree_body(mdl.clf)
    else:
        what = (f"{mdl.k}-nearest-neighbour selector over a {len(mdl.port)}-config portfolio that picks our crc kernel's\n"
                "// (CF, RPB, VEC, SUB, ITEMS) from cheap matrix features (decision log D-150, SEL2): ITEMS > 0 runs the merge path with\n"
                "// that segment size, 0 is a row split.")
        tables, body = _knn_tables(mdl), _KNN_BODY
        if row_mdl is not None:  # dedicated row-split model (items == 0 members only), used when row_only
            tables += "\n// dedicated row-split model: its own training samples, quality table (against the row-split oracle) and portfolio\n"
            tables += _knn_tables(row_mdl, "knn_row")
            body = ("  if (row_only) {\n" + _KNN_BODY.replace("knn::", "knn_row::") + "\n  }\n" + _KNN_BODY)
    return f"""// GENERATED by scripts/analysis/train_selector.py. Do not edit by hand; re-run the script.
//
// {what} LDG is on and swizzle off, like the autotune grid it
// was trained on (decision log D-093..D-097).
{info}
#pragma once
#include <algorithm>
#include <cmath>

#include "features.hpp"

namespace gespmm {{

struct SelectedConfig {{
  int cf, rpb, vec;
  int sub = 32;  // lanes per row: 32, or 16 / 8 (sub-warp mapping) for N <= 32
  int items = 0;  // > 0: merge path with this requested segment size (rows + nonzeros per segment); 0: row split
}};

// Provenance, stamped into every benchmark run's metadata (bench_gpu), so an analysis can tell
// whether a measured `selector` row was in-sample or held-out.
inline constexpr const char* kSelectorModel = "{model}";
inline constexpr const char* kSelectorTrainedOn = "{','.join(trained_on or [])}";

// Sub-warp only for N <= 32 (CF, VEC <= 2 there); never wider than N; VEC must divide N
// (same rule as scripts/analysis/ana/selector.py::clamp). Merge members (items > 0) pass through unchanged:
// their SUB is valid at every N where the model may pick them.
inline SelectedConfig clamp_config(SelectedConfig c, int N) {{
  if (c.items > 0) return c;
  if (N > 32) c.sub = 32;
  if (c.sub != 32) {{
    c.cf = std::min(c.cf, 2);
    c.vec = std::min(c.vec, 2);
  }}
  while (c.sub * c.cf * c.vec > N && (c.cf > 1 || c.vec > 1)) {{
    if (c.vec > 1) c.vec /= 2;
    else c.cf /= 2;
  }}
  if (N % c.vec) c.vec = 1;
  return c;
}}

{tables}
// row_only: vote with the dedicated row-split model (the `selector` variant, max aggregation, callers without merge path).
inline SelectedConfig select_config(const Features& f, int N, bool row_only = false) {{
{decl}
{body}
}}

}}  // namespace gespmm
"""


def test_cases_cpp(mdl, rows: pd.DataFrame, row_mdl=None) -> str:
    """C++ initializer list of (features, N, row_only, expected cfg) for tests/test_selector.cpp: every
    sample with both row_only values, plus a few off-grid widths (they hit every N bucket edge case)."""
    extra = rows.drop_duplicates("matrix").head(4)
    probes = pd.concat([extra.assign(N=n) for n in (8, 24, 48, 100, 200, 300)])  # one per N bucket, off the grid
    lines = []
    for r_only in (False, True):
        for part in (rows, probes):
            if r_only and row_mdl is not None:
                preds = row_mdl.predict(part)
            else:
                preds = mdl.predict(part, row_only=r_only) if isinstance(mdl, KnnModel) else mdl.predict(part)
            for (_, r), cfg in zip(part.iterrows(), preds):
                lines.append(f"    {{{float(r['mean_deg'])!r}, {float(r['cov'])!r}, {float(r['frac_lt32'])!r}, {int(r['M'])}, {int(r['N'])}, "
                             f"{'true' if r_only else 'false'}, {{{cfg[0]}, {cfg[1]}, {cfg[2]}, {cfg[3]}, {cfg[4]}}}}},  // {r['matrix']}")
    return ("// GENERATED by scripts/analysis/train_selector.py: Python's predictions, which the C++ selector must match.\n"
            "// {mean_deg, cov, frac_lt32, M, N, row_only, {cf, rpb, vec, sub, items}}\n" + "\n".join(lines) + "\n")


def meta_dict(ev: dict, df: pd.DataFrame) -> dict:
    h = ev["held"]
    return {
        "generated": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
        "training run ids": ", ".join(sorted(df["run_id"].dropna().astype(str).unique())[:4]),
        "training commit(s)": ", ".join(sorted(df["git_commit"].dropna().astype(str).unique())[:4]),
        "training samples": f"{ev['n_train']} (matrix, N) from {len(ev['train'])} matrices",
        "held-out geomean t_oracle/t_selected": f"{stats.geomean(h['q_selector']):.3f} on {len(h)} samples from {len(ev['test'])} matrices",
        "features": ", ".join(FEATURES),
    }
