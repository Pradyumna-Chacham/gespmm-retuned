"""S3: online autotune versus the selector, over a run of T calls (T = 800 for a GCN training run).

Online autotune: the 6-configuration portfolio (the selector's own greedy portfolio, selector.portfolio forced to
6 members, fitted on the training matrices of the fold) is timed once each on the first 6 calls (each call does
useful work, so its cost is that configuration's per-call time), then the fastest is kept for the other T - 6.
A member that cannot run at that (matrix, N) (no valid FS measurement) is skipped: its slot runs the first valid
member instead; a cell with no valid member is dropped.
Selector: every call runs the picked configuration; the one-off choosing cost is the measured `preprocess_ms` of
the `auto` rows of the same-run headline H1 (features + kNN + the merge plan when merge path is picked).
Per-call times, two sources. "FS": warm medians of the full search at the frozen tag (the specified source), oracle =
FS minimum over the same candidate family (selector.CFG_RE); the FS grid does not contain every merge member the Z2
sweep has (a third of the selector's picks), so a pick FS did not measure falls back to its Z2 time. "Z2": the Z2 warm
medians, which contain every portfolio member and every pick (no fallback), oracle = the Z2 candidate minimum.
Third source "X" (selection on one run, scoring on another, removes the winner's-curse optimism of taking the min of
6 noisy medians): online autotune picks the member whose Z2 time is lowest, but every call is charged at the FS time
of the member it ran; the selector's pick is charged at its FS time; oracle = FS minimum.
In the FS source the fallback applies to portfolio members and picks alike (a member or pick FS did not measure
uses its Z2 time), so the two policies see the same data.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import derive, selector
from . import sel_eval_core as C

CALLS = (6, 10, 25, 50, 100, 200, 400, 800, 1600, 5000)
MAIN_T = 800


def parse_cfg(name: str) -> tuple:
    m = selector.CFG_RE.match(name)
    return (int(m[1]), int(m[2]), int(m[3]), int(m[4] or 32), int(m[5] or 0))


class FS:
    def __init__(self, ctx: C.Ctx):
        self.ctx = ctx
        df = C.read_exp("FS")
        self.ds = selector.build(df, ctx.feats)
        pl = derive.pooled(df, "gpu", "warm")
        cus = pl[pl["variant"].str.startswith("cusparse")].groupby(["matrix", "N"])["t"].min()
        self.t_cus = dict(cus.items())
        ours = pl[pl["variant"].str.startswith("crc_")].groupby(["matrix", "N"])["t"].min()  # any of our variants (knobs the selector cannot pick too)
        self.t_best_any = dict(ours.items())
        h = [pd.read_csv(f, low_memory=False, usecols=["matrix", "N", "variant", "preprocess_ms", "timing_mode", "status"])
             for f in sorted(glob.glob(os.path.join(C.RAW, "H1", "gpu_*.csv")))]
        h = pd.concat(h)
        h = h[(h["timing_mode"] == "warm") & (h["status"] == "ok")]
        self.c_auto = h[h["variant"] == "auto"].groupby(["matrix", "N"])["preprocess_ms"].median().to_dict()
        self.c_selector = h[h["variant"] == "selector"].groupby(["matrix", "N"])["preprocess_ms"].median().to_dict()
        self.c_default = float(np.median(list(self.c_auto.values())))

    def t_cfg(self, m, n, c, src="FS") -> float:
        return self.t_cfg_fb(m, n, c, src)[0]

    def t_cfg_fb(self, m, n, c, src="FS") -> tuple[float, bool]:
        """(time, used the Z2 fallback). FS source: the FS time, else the Z2 time of the same configuration."""
        c = selector.clampc(c, int(n))
        if src == "FS":
            t = selector.time_of(self.ds, m, int(n), c)
            if np.isfinite(t):
                return t, False
            return selector.time_of(self.ctx.ds, m, int(n), c), True
        return selector.time_of(self.ctx.ds, m, int(n), c), False

    def t_pick(self, m, n, c, src="FS") -> tuple[float, bool]:
        return self.t_cfg_fb(m, n, c, src)


def cell_records(fs: FS, rows: pd.DataFrame, picks: dict, portfolio: list, tag: dict, src: str = "FS") -> list:
    """rows: (matrix, N) samples; picks: {"auto": cfgs, "selector": cfgs} aligned with rows."""
    recs = []
    for i, r in enumerate(rows.itertuples()):
        m, n = r.matrix, int(r.N)
        t_or = (fs.ds if src in ("FS", "X") else fs.ctx.ds).oracle.get((m, n), np.nan)
        csrc = "FS" if src == "X" else src
        memfb = [fs.t_cfg_fb(m, n, c, csrc) for c in portfolio]
        mem = np.array([x[0] for x in memfb], dtype=float)
        ok = np.isfinite(mem)
        sel = np.array([fs.t_cfg_fb(m, n, c, "Z2")[0] for c in portfolio], dtype=float) if src == "X" else mem  # what the online policy sees when it chooses
        if not ok.any() or not np.isfinite(t_or):
            continue
        if src == "X":
            ok = ok & np.isfinite(sel)
            if not ok.any():
                continue
        first_valid = mem[ok][0]
        phase = float(mem[ok].sum() + (len(portfolio) - ok.sum()) * first_valid)  # cost of the first 6 calls
        rec = {**tag, "times": src, "matrix": m, "N": n, "family": r.family, "t_oracle_fs": t_or, "t_cusparse_fs": (fs.t_cus if src in ("FS", "X") else fs.ctx.t_cus).get((m, n), np.nan),
               "t_best_any_fs": fs.t_best_any.get((m, n), np.nan),
               "online_first6_ms": phase, "online_best_ms": float(mem[ok][np.argmin(sel[ok])]), "online_unavailable_members": int((~ok).sum()), "online_z2_fallback_members": int(sum(x[1] for x in memfb)),
               "choose_cost_ms": fs.c_auto.get((m, n), fs.c_default), "choose_cost_selector_ms": fs.c_selector.get((m, n), fs.c_default)}
        for pol, cfgs in picks.items():
            t, fb = fs.t_pick(m, n, cfgs[i], csrc)
            rec[f"t_{pol}_fs"], rec[f"{pol}_z2_fallback"] = t, fb
        recs.append(rec)
    return recs


def totals(cells: pd.DataFrame, T: int) -> pd.DataFrame:
    """Total time (ms) of T calls per policy, per cell."""
    o = pd.DataFrame(index=cells.index)
    o["online"] = cells["online_first6_ms"] + (T - 6) * cells["online_best_ms"]
    o["auto"] = T * cells["t_auto_fs"] + cells["choose_cost_ms"]
    o["selector"] = T * cells["t_selector_fs"] + cells["choose_cost_selector_ms"]
    o["oracle"] = T * cells["t_oracle_fs"]
    o["cusparse"] = T * cells["t_cusparse_fs"]
    return o


def summarize(cells: pd.DataFrame, group=("times", "protocol", "repeat"), calls=CALLS) -> pd.DataFrame:
    rows = []
    for key, g in cells.groupby(list(group)):
        for T in calls:
            o = totals(g, T)
            rows.append({**dict(zip(group, key if isinstance(key, tuple) else (key,))), "T": T, "cells": len(g),
                         "online_over_auto": C.gm(o["online"] / o["auto"]), "online_over_selector": C.gm(o["online"] / o["selector"]),
                         "auto_over_oracle": C.gm(o["auto"] / o["oracle"]), "selector_over_oracle": C.gm(o["selector"] / o["oracle"]),
                         "online_over_oracle": C.gm(o["online"] / o["oracle"]),
                         "cusparse_over_auto": C.gm(o["cusparse"] / o["auto"]), "cusparse_over_online": C.gm(o["cusparse"] / o["online"]),
                         "share_online_beats_auto": float((o["online"] < o["auto"]).mean()),
                         "share_online_beats_selector": float((o["online"] < o["selector"]).mean()),
                         "share_online_best_member_faster_than_auto_pick": float((g["online_best_ms"] < g["t_auto_fs"]).mean())})
    return pd.DataFrame(rows)
