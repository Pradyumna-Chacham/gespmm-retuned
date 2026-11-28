"""S3b: hybrid(k) = the selector's own top-k configurations, timed once each on the first k calls, then the fastest kept.

Ranking used: the kNN's own vote (ana.selector.KnnModel.vote): the k = 5 nearest training samples vote with their measured
quality q = t_oracle / t of each portfolio member; a member's score is the geomean of those q over the neighbours (a predicted
relative time, 1 = as fast as the oracle). Only members available at the query's N bucket take part. The members are sorted by
score (ties by portfolio order, as vote() breaks them), passed through clampc like vote(), and de-duplicated, so rank 1 is
exactly what `auto` picks (asserted). Top-k lists may mix merge (items > 0) and row-split members.
Cost model as S3: call j <= k runs rank-j config and costs that config's time; later calls cost the config with the lowest time
seen (selection time; for source X selection uses Z2 times and charging uses FS times). Hybrid pays the same one-off choosing
cost as `auto`; online-6 is charged none (as in S3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import selector
from . import sel_eval_core as C
from . import sel_eval_online as O

KMAX = 4
T_TAB = (1, 6, 25, 100, 800, 10000)
T_GRID = np.unique(np.concatenate([np.arange(1, 101), np.round(np.geomspace(100, 10000, 120)).astype(int), np.array(T_TAB)]))


def ranked_cfgs(model, x_std: np.ndarray, n: int, kmax: int = KMAX) -> list:
    idx = np.argsort(((model.X - x_std) ** 2).sum(axis=1), kind="stable")[: model.k]
    b = selector.n_bucket(n)

    def scores(allowed):
        out = []
        for j in range(len(model.port)):
            if not allowed(j):
                continue
            q = model.Q[idx, j]
            q = q[np.isfinite(q) & (q > 0)]
            if len(q):
                out.append((float(np.exp(np.log(q).sum() / len(q))), j))
        return out
    sc = scores(lambda j: model.avail[j, b])
    if not sc:
        sc = scores(lambda j: model.port[j][4] == 0)
    sc.sort(key=lambda t: (-t[0], t[1]))
    res = []
    for _, j in sc:
        c = selector.clampc(model.port[j], n)
        if c not in res:
            res.append(c)
        if len(res) == kmax:
            break
    return res


def topk_for_rows(model, rows: pd.DataFrame, kmax: int = KMAX) -> list:
    X = (selector.make_X(rows) - model.mu) / model.sd
    out = [ranked_cfgs(model, x, int(n), kmax) for x, n in zip(X, rows["N"].values)]
    top1 = model.predict(rows)
    assert all(o[0] == t for o, t in zip(out, top1)), "rank 1 differs from auto's pick"
    return out


def encode(lists: list) -> list:
    return [";".join(selector.cfg_name(c) for c in l) for l in lists]


def cell_records(fs: O.FS, rows: pd.DataFrame, topk: list, portfolio: list, tag: dict, src: str) -> list:
    csrc = "FS" if src == "X" else src
    ds_or = fs.ds if src in ("FS", "X") else fs.ctx.ds
    recs = []
    for i, r in enumerate(rows.itertuples()):
        m, n = r.matrix, int(r.N)
        t_or = ds_or.oracle.get((m, n), np.nan)
        lst = topk[i]
        ch = np.full(KMAX, np.nan); se = np.full(KMAX, np.nan); mg = np.zeros(KMAX, bool)
        for j, c in enumerate(lst):
            ch[j] = fs.t_cfg_fb(m, n, c, csrc)[0]
            se[j] = fs.t_cfg_fb(m, n, c, "Z2" if src == "X" else csrc)[0]
            mg[j] = c[4] > 0
        pch = np.array([fs.t_cfg_fb(m, n, c, csrc)[0] for c in portfolio], float)
        pse = np.array([fs.t_cfg_fb(m, n, c, "Z2" if src == "X" else csrc)[0] for c in portfolio], float)
        ok = np.isfinite(pch) & np.isfinite(pse)
        if not np.isfinite(t_or) or not np.isfinite(ch[0]) or not ok.any():
            continue
        pcost = np.where(ok, pch, pch[ok][0])
        psel = np.where(ok, pse, np.inf)
        rec = {**tag, "times": src, "matrix": m, "N": n, "family": r.family, "t_oracle": t_or, "choose_cost_ms": fs.c_auto.get((m, n), fs.c_default),
               "k_avail": len(lst)}
        for j in range(KMAX):
            rec[f"charge{j + 1}"], rec[f"sel{j + 1}"], rec[f"merge{j + 1}"] = ch[j], se[j], bool(mg[j])
        for j in range(len(portfolio)):
            rec[f"pcharge{j + 1}"], rec[f"psel{j + 1}"] = pcost[j], psel[j]
        recs.append(rec)
    return recs


def _cost(charge: np.ndarray, sel: np.ndarray, k: int, T: np.ndarray):
    """(cells, len(T)) total time of the first-k-then-best policy; slots beyond the available ones are ignored."""
    kk = np.isfinite(charge[:, :k]).sum(axis=1).clip(1)  # effective k per cell
    ch = np.where(np.isfinite(charge[:, :k]), charge[:, :k], 0.0)
    cum = np.cumsum(ch, axis=1)
    s = np.where(np.isfinite(sel[:, :k]) & np.isfinite(charge[:, :k]), sel[:, :k], np.inf)
    b = ch[np.arange(len(ch)), np.argmin(s, axis=1)]
    trial = np.minimum(T[None, :], kk[:, None])
    c = np.take_along_axis(cum, trial - 1, axis=1) + np.maximum(T[None, :] - kk[:, None], 0) * b[:, None]
    return c, b, np.argmin(s, axis=1)


def evaluate(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (times, protocol, repeat): geomean total-time ratios on T_GRID and after-trial statistics."""
    curves, stats_ = [], []
    for key, g in cells.groupby(["times", "protocol", "repeat"]):
        g = g.reset_index(drop=True)
        T = T_GRID
        ch = g[[f"charge{j}" for j in range(1, KMAX + 1)]].values
        se = g[[f"sel{j}" for j in range(1, KMAX + 1)]].values
        mg = g[[f"merge{j}" for j in range(1, KMAX + 1)]].values
        pch = g[[f"pcharge{j}" for j in range(1, 7)]].values
        pse = g[[f"psel{j}" for j in range(1, 7)]].values
        cc = g["choose_cost_ms"].values[:, None]
        tot, best, arg = {}, {}, {}
        for k in range(1, KMAX + 1):
            c, b, a = _cost(ch, se, k, T)
            tot[f"hybrid{k}"], best[f"hybrid{k}"], arg[f"hybrid{k}"] = c + cc, b, a
        c, b, a = _cost(pch, pse, 6, T)
        tot["online6"], best["online6"], arg["online6"] = c, b, a
        orc = g["t_oracle"].values[:, None] * T[None, :]
        gm = lambda x: np.exp(np.log(x).mean(axis=0))  # noqa: E731
        for pol in tot:
            curves.append(pd.DataFrame({"times": key[0], "protocol": key[1], "repeat": key[2], "T": T, "policy": pol,
                                        "ratio_vs_selector": gm(tot[pol] / tot["hybrid1"]), "ratio_vs_online6": gm(tot[pol] / tot["online6"]),
                                        "total_over_oracle": gm(tot[pol] / orc)}))
            q = g["t_oracle"].values / best[pol]
            st = {"times": key[0], "protocol": key[1], "repeat": key[2], "policy": pol, "cells": len(g), "oracle_fraction_after_trial": float(np.exp(np.log(q).mean()))}
            if pol.startswith("hybrid"):
                k = int(pol[-1])
                kk = np.isfinite(ch[:, :k]).sum(axis=1).clip(1)
                kept_merge = mg[np.arange(len(g)), arg[pol]]
                st.update({"share_keeps_other_config_than_selector": float((arg[pol] != 0).mean()),
                           "share_topk_mixes_merge_and_row": float(((mg[:, :k] & (np.arange(k)[None, :] < kk[:, None])).any(axis=1) &
                                                                    (~mg[:, :k] & (np.arange(k)[None, :] < kk[:, None])).any(axis=1)).mean()),
                           "share_merge_to_row": float((mg[:, 0] & ~kept_merge).mean()), "share_row_to_merge": float((~mg[:, 0] & kept_merge).mean()),
                           "share_selector_pick_is_merge": float(mg[:, 0].mean())})
            stats_.append(st)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(stats_)
