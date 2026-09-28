"""Parse Nsight Compute raw-page CSVs (ncu --import X --print-nvtx-rename kernel --csv --page raw).

Each kernel row's name starts with "variant@N/"; one variant call can launch several kernels
(cuSPARSE does), so counters are summed per (matrix, variant, N) and percentages are
duration-weighted.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

SUM = ["gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__bytes_op_write.sum",
       "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
       "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
       "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
       "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum", "smsp__inst_executed.sum",
       "smsp__inst_executed_op_global_ld.sum", "smsp__inst_executed_op_shared_ld.sum"]
STALLS = ["long_scoreboard", "short_scoreboard", "barrier", "membar", "wait", "not_selected", "lg_throttle",
          "mio_throttle", "no_instruction", "math_pipe_throttle", "selected"]
STALL_COLS = [f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio" for s in STALLS]
WEIGHTED = ["sm__throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct", "l1tex__t_sector_hit_rate.pct",
            "lts__t_sector_hit_rate.pct", "sm__warps_active.avg.pct_of_peak_sustained_active",
            "smsp__thread_inst_executed_per_inst_executed.ratio", "sm__inst_executed.avg.per_cycle_active"] + STALL_COLS
NAME_RE = re.compile(r"^(?P<variant>[^@/]+)@(?P<N>\d+)/")


# ncu's raw page stores values in scaled units given by the CSV's second row (SI prefixes).
UNIT_SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
              "nsecond": 1, "usecond": 1e3, "msecond": 1e6, "second": 1e9,
              "ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9}


def _num(s: pd.Series, unit: str = "") -> pd.Series:
    v = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")
    return v * UNIT_SCALE.get(str(unit).strip(), 1)


def load_ncu(raw_root: str) -> pd.DataFrame:
    frames = []
    for path in glob.glob(os.path.join(raw_root, "**", "ncu_*.csv"), recursive=True):
        if path.endswith(".bench.csv"):
            continue
        base = os.path.basename(path)[:-4]                      # ncu_<mode>_<matrix>
        parts = base.split("_", 2)
        if len(parts) < 3:
            continue
        mode, matrix = parts[1], parts[2]
        df = pd.read_csv(path, low_memory=False)
        if "Kernel Name" not in df.columns or len(df) < 2:
            continue
        units = df.iloc[0]                                       # row 0 holds units
        df = df.iloc[1:].copy()
        m = df["Kernel Name"].astype(str).str.extract(NAME_RE)
        df["variant"], df["N"] = m["variant"], pd.to_numeric(m["N"], errors="coerce")
        df = df[df["variant"].notna()]
        df["matrix"], df["mode"], df["exp"] = matrix, mode, os.path.basename(os.path.dirname(path))
        for c in SUM + WEIGHTED + ["sm__cycles_active.max", "sm__cycles_active.avg", "launch__registers_per_thread",
                                   "launch__waves_per_multiprocessor"]:
            if c in df.columns:
                df[c] = _num(df[c], units.get(c, ""))              # bytes and ns after scaling
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True, sort=False)
    out = []
    for key, g in raw.groupby(["exp", "mode", "matrix", "variant", "N"]):
        r = dict(zip(["exp", "mode", "matrix", "variant", "N"], key))
        dur = g["gpu__time_duration.sum"]
        w = dur / dur.sum() if dur.sum() > 0 else pd.Series(1 / len(g), index=g.index)
        for c in SUM:
            if c in g:
                r[c] = g[c].sum()
        for c in WEIGHTED:
            if c in g:
                r[c] = float((g[c] * w).sum())
        main = g.loc[dur.idxmax()]                               # the kernel that dominates the call
        r["kernels"] = len(g)
        r["regs"] = main.get("launch__registers_per_thread", np.nan)
        r["waves"] = main.get("launch__waves_per_multiprocessor", np.nan)
        mx, av = main.get("sm__cycles_active.max", np.nan), main.get("sm__cycles_active.avg", np.nan)
        r["sm_imbalance"] = mx / av if av else np.nan
        out.append(r)
    res = pd.DataFrame(out)
    res["dram_bytes"] = res.get("dram__bytes_op_read.sum", 0) + res.get("dram__bytes_op_write.sum", 0)
    res["time_ms"] = res["gpu__time_duration.sum"] / 1e6        # ns -> ms
    sec, req = res.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"), res.get("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
    if sec is not None and req is not None:
        res["sectors_per_request"] = sec / req
    return res
