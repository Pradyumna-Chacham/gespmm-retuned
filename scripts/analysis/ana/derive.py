"""Derived per-(matrix, N) quantities: best cuSPARSE, paper configuration, tuned optimum,
CPU best, and the speedups/ratios every figure uses.

Measurements of the same (matrix, N, variant) from several experiments are pooled by their
median, so e.g. the paper configuration measured in both X1 and X2 counts once.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

LEGACY_BY_CF = {1: "legacy1", 2: "legacy2", 4: "legacy3", 8: "legacy4"}
PAPER_OURS = "crc_cf2_rpb8_v1_ldg0_sw0"          # our kernel at the paper's settings
PAPER_OURS_BY_CF = {cf: f"crc_cf{cf}_rpb8_v1_ldg0_sw0" for cf in (1, 2, 4, 8)}
NAIVE_OURS = "naive_cf1_rpb8"
CRC_RE = re.compile(r"crc_cf(\d+)_rpb(\d+)_v(\d+)_ldg(\d)_sw(\d)")


POOLED_EXTRA = ["energy_mj_per_launch", "gflops_per_w", "power_w_avg", "sm_clock_mhz_avg", "regs_per_thread",
                "occ_theoretical", "blocks_per_sm", "waves"]


def is_ours(v: str) -> bool:
    # atomic merge twins (_mpa, D-166) are a non-deterministic comparison row, never a tuned candidate
    return (v.startswith("crc_") or v.startswith("naive_")) and "_mpa" not in v


def pooled(df: pd.DataFrame, backend: str, timing_mode: str | None = None) -> pd.DataFrame:
    """Valid rows of one backend collapsed to one time per (matrix, N, variant, threads)."""
    d = df[df["valid"] & (df["backend"] == backend)]
    if timing_mode:
        d = d[d["timing_mode"] == timing_mode]
    d = d.copy()
    for c in POOLED_EXTRA:  # schema-v1 rows lack them
        if c not in d:
            d[c] = np.nan
    agg = d.groupby(["matrix", "N", "variant", "threads"], as_index=False).agg(
        t=("time_ms_med", "median"), cv=("time_ms_cv", "max"), gflops=("gflops", "median"),
        cf=("cf", "first"), rpb=("rpb", "first"), vec=("vec", "first"), ldg=("ldg", "first"),
        swizzle=("swizzle", "first"), kernel=("kernel", "first"), preprocess_ms=("preprocess_ms", "median"),
        imbalance=("imbalance", "median"), sched=("sched", "first"), nb=("nb", "first"), simd=("simd", "first"),
        nnz=("nnz", "first"), n_exp=("exp", "nunique"),
        energy_mj=("energy_mj_per_launch", "median"), gflops_per_w=("gflops_per_w", "median"),
        power_w=("power_w_avg", "median"), sm_clock=("sm_clock_mhz_avg", "median"),
        regs=("regs_per_thread", "first"), occ=("occ_theoretical", "first"), blocks_per_sm=("blocks_per_sm", "first"),
        waves=("waves", "median"))
    agg["split"] = agg["variant"].astype(str).str.contains("_sp1", regex=False).astype(int)  # long-row split (I-20)
    agg["bins"] = agg["variant"].astype(str).str.contains("_bin1", regex=False).astype(int)  # row binning (A1)
    agg["sub"] = agg["variant"].astype(str).str.extract(r"_sub(\d+)")[0].fillna(32).astype(int)  # sub-warp (I-13)
    agg["tile"] = agg["variant"].astype(str).str.extract(r"_t(\d+)$")[0].fillna(32).astype(int)  # column tile (I-17)
    agg["merge"] = agg["variant"].astype(str).str.extract(r"_mp[fa]?(\d+)$")[0].fillna(0).astype(int)  # merge path (D-159; _mpf D-167, _mpa D-166)
    return agg


OPTIONAL_GPU_COLS = ("t_cusparse_best", "t_tuned", "t_tuned_nosw", "t_tuned_sw", "swizzle_preprocess_ms", "t_tuned_sp",
                     "split_preprocess_ms", "t_tuned_sub", "t_tuned_fullwarp", "t_tuned_t64", "t_best_vec1",
                     "t_tuned_merge", "t_tuned_rowsplit", "merge_preprocess_ms", "t_tuned_bin", "t_tuned_row", "tuned_decomp")


def gpu_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (matrix, N) with the times of the reference variants and the tuned optimum."""
    g = pooled(df, "gpu", "warm")
    rows = []
    for (m, n), grp in g.groupby(["matrix", "N"]):
        t = grp.set_index("variant")["t"]
        cv = grp.set_index("variant")["cv"]
        r = {"matrix": m, "N": n, "nnz": grp["nnz"].iloc[0]}
        cs = grp[grp["variant"].str.startswith("cusparse")]
        if len(cs):
            best = cs.loc[cs["t"].idxmin()]
            r.update(t_cusparse_best=best["t"], cusparse_best=best["variant"], cv_cusparse=best["cv"])
        r["t_cusparse_default"] = t.get("cusparse_default", np.nan)
        for v in ("legacy0", "legacy1", "legacy2", "legacy3", "legacy4"):
            r[f"t_{v}"] = t.get(v, np.nan)
        r["t_paper_ours"] = t.get(PAPER_OURS, np.nan)
        r["t_naive_ours"] = t.get(NAIVE_OURS, np.nan)
        r["t_crc1_ours"] = t.get(PAPER_OURS_BY_CF[1], np.nan)
        ours = grp[grp["variant"].map(is_ours)]
        if len(ours):
            best = ours.loc[ours["t"].idxmin()]
            r.update(t_tuned=best["t"], tuned=best["variant"], tuned_cf=best["cf"], tuned_rpb=best["rpb"],
                     tuned_vec=best["vec"], tuned_sw=best["swizzle"], cv_tuned=best["cv"], n_configs=len(ours))
            r["tuned_decomp"] = "merge" if best["merge"] > 0 else "bin" if best["bins"] == 1 else "row"
            rw = ours[(ours["merge"] == 0) & (ours["bins"] == 0)]
            if len(rw):  # row split with any of its knobs (sw, sp, sub, tile)
                r["t_tuned_row"] = rw["t"].min()
            full = ours[ours["sub"] == 32]
            sw_ = ours[ours["sub"] != 32]
            if len(sw_):  # sub-warp mapping vs the best full-warp config (N <= 32)
                r["t_tuned_sub"] = sw_["t"].min()
                r["t_tuned_fullwarp"] = full["t"].min() if len(full) else np.nan
            plain = (ours["split"] != 1) & (ours["bins"] != 1) & (ours["sub"] == 32) & (ours["tile"] == 32) & (ours["merge"] == 0)
            ns = ours[(ours["swizzle"] != 1) & plain]
            if len(ns):
                r["t_tuned_nosw"] = ns["t"].min()
            sp = ours[ours["split"] == 1]
            if len(sp):  # long-row split vs the best plain config
                r["t_tuned_sp"] = sp["t"].min()
                r["split_preprocess_ms"] = sp["preprocess_ms"].median()
            bn = ours[ours["bins"] == 1]
            if len(bn):  # row binning (A1)
                r["t_tuned_bin"] = bn["t"].min()
            mp = ours[ours["merge"] > 0]
            if len(mp):  # merge path (D-159) vs the best row-split config of any kind
                r["t_tuned_merge"] = mp["t"].min()
                r["merge_preprocess_ms"] = mp["preprocess_ms"].median()
                rs = ours[ours["merge"] == 0]
                r["t_tuned_rowsplit"] = rs["t"].min() if len(rs) else np.nan
            t64 = ours[ours["tile"] == 64]
            if len(t64):  # 64-wide column tile vs the best 32-wide config
                r["t_tuned_t64"] = t64["t"].min()
            sw = ours[(ours["swizzle"] == 1) & plain]
            if len(sw):
                r["t_tuned_sw"] = sw["t"].min()
                r["swizzle_preprocess_ms"] = sw["preprocess_ms"].median()
            crc = ours[(ours["kernel"] == "crc") & (ours["swizzle"] != 1) & plain]
            if len(crc):
                r["t_best_vec1"] = crc[crc["vec"] == 1]["t"].min()
                for cf in (1, 2, 4, 8):
                    r[f"t_best_cf{cf}"] = crc[crc["cf"] == cf]["t"].min() if (crc["cf"] == cf).any() else np.nan
        r["cv_paper"] = cv.get(PAPER_OURS, np.nan)
        rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in OPTIONAL_GPU_COLS:  # a partial dataset (no swizzle / split / ... runs) still yields every column
        if col not in out:
            out[col] = np.nan
    fl = lambda col: 2.0 * out["nnz"] * out["N"] / (out[col] * 1e6)  # noqa: E731
    for col in ("t_cusparse_best", "t_legacy2", "t_paper_ours", "t_tuned"):
        if col in out:
            out["gflops_" + col[2:]] = fl(col)
    sp = lambda a, b: out[b] / out[a] if a in out and b in out else np.nan  # noqa: E731  speedup of a over b
    out["sp_tuned_vs_cusparse"] = sp("t_tuned", "t_cusparse_best")
    out["sp_legacy2_vs_cusparse"] = sp("t_legacy2", "t_cusparse_best")
    out["sp_paper_vs_cusparse"] = sp("t_paper_ours", "t_cusparse_best")
    out["sp_tuned_vs_legacy2"] = sp("t_tuned", "t_legacy2")
    out["sp_tuned_vs_paper"] = sp("t_tuned", "t_paper_ours")
    out["sp_ours_vs_legacy_same_cfg"] = sp("t_paper_ours", "t_legacy2")
    out["sp_crc_vs_naive"] = sp("t_crc1_ours", "t_naive_ours")
    out["sp_legacy_crc_vs_naive"] = sp("t_legacy1", "t_legacy0")
    out["sp_swizzle"] = sp("t_tuned_sw", "t_tuned_nosw")
    out["sp_split"] = sp("t_tuned_sp", "t_tuned_nosw")
    out["sp_subwarp"] = sp("t_tuned_sub", "t_tuned_fullwarp")
    out["sp_tile64"] = sp("t_tuned_t64", "t_tuned_nosw")
    out["sp_merge"] = sp("t_tuned_merge", "t_tuned_rowsplit")
    out["sp_merge_vs_row"] = sp("t_tuned_merge", "t_tuned_row")
    out["sp_bin_vs_row"] = sp("t_tuned_bin", "t_tuned_row")
    out["sp_row_vs_cusparse"] = sp("t_tuned_row", "t_cusparse_best")
    return out


def cpu_table(df: pd.DataFrame, threads: int = 16) -> pd.DataFrame:
    """One row per (matrix, N): serial, best OpenMP, MKL, per-schedule times at `threads`."""
    c = pooled(df, "cpu", "wall")
    rows = []
    for (m, n), grp in c.groupby(["matrix", "N"]):
        r = {"matrix": m, "N": n, "nnz": grp["nnz"].iloc[0]}
        ser = grp[grp["variant"] == "serial"]
        r["t_serial"] = ser["t"].min() if len(ser) else np.nan
        at = grp[grp["threads"] == threads]
        base = at[~at["variant"].str.contains("+pk", regex=False)]  # packing rows only feed the t_*_pk0 / t_merge columns
        omp = base[base["kernel"].isin(["omp", "blocked"]) & base["simd"].fillna(512).eq(512)]
        if len(omp):
            b = omp.loc[omp["t"].idxmin()]
            r.update(t_omp_best=b["t"], omp_best=b["variant"])
        for label, v in (("static", "omp:static:0"), ("dynamic", "omp:dynamic:64"), ("guided", "omp:guided:0")):
            row = base[base["variant"] == v]
            r[f"t_{label}"] = row["t"].min() if len(row) else np.nan
            r[f"imb_{label}"] = row["imbalance"].min() if len(row) else np.nan
        mkl = at[at["variant"] == "mkl"]
        r["t_mkl"] = mkl["t"].min() if len(mkl) else np.nan
        r["mkl_preprocess_ms"] = mkl["preprocess_ms"].median() if len(mkl) else np.nan
        cands = [x for x in (r.get("t_omp_best", np.nan), r["t_mkl"]) if np.isfinite(x)]
        r["t_cpu_best"] = min(cands) if cands else np.nan
        for simd in (256, 0):
            row = base[base["variant"] == f"omp:dynamic:64@{simd}"]
            r[f"t_simd{simd}"] = row["t"].min() if len(row) else np.nan
        for col, v in (("t_dynamic_pk0", "omp:dynamic:64+pk0"), ("t_merge", "merge"), ("t_merge_pk0", "merge+pk0")):
            row = at[at["variant"] == v]
            r[col] = row["t"].min() if len(row) else np.nan
        blk = base[base["kernel"] == "blocked"]
        r["t_blocked_best"] = blk["t"].min() if len(blk) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def config_landscape(df: pd.DataFrame, matrix: str, n: int) -> pd.DataFrame:
    """Best time per (CF, RPB) over VEC for one matrix and N (crc, LDG on, no swizzle)."""
    g = pooled(df, "gpu", "warm")
    g = g[(g["matrix"] == matrix) & (g["N"] == n) & (g["kernel"] == "crc") & (g["swizzle"] != 1)]
    if g.empty:
        return pd.DataFrame()
    return g.groupby(["cf", "rpb"])["t"].min().unstack("rpb")
