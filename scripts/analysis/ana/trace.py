"""Per-warp timelines from `bench_gpu --trace` (Should item I-10, decision D-128).

A .trace file is "TRC1", int32 M, N, SM count, pad, then M records (one per warp of column block
0): uint64 start and end (%globaltimer, ns), int32 row, row length, SM id, pad.

Merge-path traces (header pad = 1, "kind" 1) have one record per segment instead: M is the segment
count, `len` the segment's items (rows + nonzeros) and the record's pad the ns spent in the fix-up
(from the first arrive to the end). Older files have header pad 0 (kind 0, one record per row).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

REC = np.dtype([("t0", "<u8"), ("t1", "<u8"), ("row", "<i4"), ("len", "<i4"), ("sm", "<i4"), ("pad", "<i4")])
NAME_RE = re.compile(r"(?P<matrix>.+)__(?P<variant>.+)_sw(?P<sw>[01])_N(?P<N>\d+)\.trace$")


def read(path: str) -> tuple[dict, np.ndarray]:
    with open(path, "rb") as f:
        if f.read(4) != b"TRC1":
            raise ValueError(f"{path}: not a trace file")
        M, N, sms, kind = np.frombuffer(f.read(16), dtype="<i4")
        rec = np.frombuffer(f.read(), dtype=REC, count=int(M))
    return {"M": int(M), "N": int(N), "sms": int(sms), "kind": int(kind)}, rec[rec["t1"] > 0]


def summarize(rec: np.ndarray, sms: int, kind: int = 0) -> dict:
    """Makespan and how unevenly the SMs finish: tail = time between the median SM finishing and the
    last one (the part of the kernel where most SMs sit idle)."""
    t0 = rec["t0"].min()
    end_by_sm = pd.Series(rec["t1"] - t0).groupby(rec["sm"]).max()
    makespan = float(end_by_sm.max())
    dur = (rec["t1"] - rec["t0"]).astype(np.float64)
    k = int(np.argmax(dur))
    return {"makespan_us": makespan / 1e3, "tail_share": (makespan - float(end_by_sm.median())) / makespan,
            "sm_end_cv": float(end_by_sm.std() / end_by_sm.mean()), "sms_used": int(end_by_sm.size),
            # mean number of warps working per SM over the kernel (48 is the hardware limit)
            "mean_active_warps": float(dur.sum()) / (makespan * sms),
            # one warp owns one row: the longest warp bounds the kernel from below
            "longest_warp_share": float(dur[k]) / makespan, "longest_row": int(rec["len"][k]),
            # segment traces: share of all warp time spent in the fix-up (fences, atomics, ordered sum)
            "fix_share": float(rec["pad"].astype(np.float64).sum()) / float(dur.sum()) if kind == 1 and dur.sum() > 0 else float("nan")}


def load_all(raw_root: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(raw_root, "**", "*.trace"), recursive=True)):
        m = NAME_RE.search(os.path.basename(path))
        if not m:
            continue
        hdr, rec = read(path)
        if len(rec) == 0:
            continue
        rows.append({**m.groupdict(), "sw": int(m["sw"]), "N": int(m["N"]), "path": path, "kind": hdr["kind"],
                     **summarize(rec, hdr["sms"], hdr["kind"])})
    return pd.DataFrame(rows)
