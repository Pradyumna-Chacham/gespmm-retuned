"""Analytical memory-traffic model of the GE-SpMM kernels (Should item I-8, decision D-127).

Counts the 32-byte sectors the kernels request from global memory (Nsight Compute's
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum) from the matrix structure alone, per configuration:

  B gathers   every nonzero reads its B row segment once per output column: nnz * N / 8 sectors
              (N a multiple of 8; the row segments are 128-byte aligned).
  A, CRC      per row and column block: 2 rowptr loads (1 sector each) + the colind and val tiles,
              32 nonzeros at a time, counted with their real 32-byte alignment; + 1 perm load per row
              when the rows are swizzled. Repeated for each of ceil(N / (32 CF VEC)) column blocks.
  A, naive    every lane loads the same colind / val element, one broadcast sector each per nonzero,
              + 2 rowptr sectors per row, for each of ceil(N / (32 CF)) column blocks.

The authors' kernels load exactly like ours (legacy0 = naive CF 1, legacy1..4 = CRC CF 1, 2, 4, 8),
except that their naive kernel packs 32/N rows into a warp when N < 32 (packed_naive_a).
It also gives the compulsory DRAM traffic (A once, the B rows actually touched once), the lower bound
the L2 cache would reach with perfect reuse, and the B column slice (K x 32 CF VEC floats) that
the grid order keeps live: whether it fits in L2 decides how close DRAM traffic gets to that bound.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

LEGACY = {"legacy0": ("naive", 1), "legacy1": ("crc", 1), "legacy2": ("crc", 2), "legacy3": ("crc", 4), "legacy4": ("crc", 8)}
CRC_RE = re.compile(r"crc_cf(\d+)_rpb(\d+)_v(\d+)_ldg(\d)_sw(\d)")
NAIVE_RE = re.compile(r"naive_cf(\d+)_rpb(\d+)")


def parse_variant(v: str):
    """(kernel, cf, vec, swizzle) for our and the authors' kernels, None for cuSPARSE and others."""
    if v in LEGACY:
        k, cf = LEGACY[v]
        return k, cf, 1, 0
    m = CRC_RE.fullmatch(v)
    if m:
        return "crc", int(m.group(1)), int(m.group(3)), int(m.group(5))
    m = NAIVE_RE.fullmatch(v)
    if m:
        return "naive", int(m.group(1)), 1, 0
    return None


def read_rowptr_colind(path: str):
    with open(path, "rb") as f:
        if f.read(4) != b"CSR1":
            raise ValueError(f"{path}: not a .csrbin file")
        M, K, nnz = (int(x) for x in np.frombuffer(f.read(24), dtype="<i8"))
        rowptr = np.frombuffer(f.read(4 * (M + 1)), dtype="<i4").astype(np.int64)
        colind = np.frombuffer(f.read(4 * nnz), dtype="<i4")
    return M, K, rowptr, colind


class MatrixTraffic:
    """Structure-only sector counts for one matrix (computed once, reused for every config)."""

    def __init__(self, path: str):
        self.M, self.K, rowptr, colind = read_rowptr_colind(path)
        self.nnz = int(rowptr[-1])
        lens = np.diff(rowptr)
        # CRC tiles: every row is cut into 32-nonzero tiles; a tile of `cnt` 4-byte elements starting
        # at element p touches floor((p+cnt-1)/8) - floor(p/8) + 1 sectors (cudaMalloc aligns to 256 B)
        ntiles = (lens + 31) // 32
        row_of_tile = np.repeat(np.arange(self.M), ntiles)
        k = np.arange(ntiles.sum()) - np.repeat(np.cumsum(ntiles) - ntiles, ntiles)
        start = rowptr[:-1][row_of_tile] + 32 * k
        cnt = np.minimum(32, lens[row_of_tile] - 32 * k)
        self.tile_sectors = int(((start + cnt - 1) // 8 - start // 8 + 1).sum())
        self.unique_cols = int(np.unique(colind).size) if self.nnz else 0
        self._rowptr, self._lens = rowptr, lens

    def packed_naive_a(self, g: int) -> int:
        """A sectors of the authors' naive kernel when N < 32: blockDim.x = N puts g = 32/N consecutive
        rows in one warp. Consecutive rows are contiguous in CSR, so at step k two neighbours' colind
        (and val) loads fall in one sector iff the first row has < 8 nonzeros and
        floor((lo+k)/8) == floor((lo+len+k)/8). rowptr: 2 requests of g consecutive entries per group.
        Assumes the g rows step through their loops in lockstep. They don't quite: each half-warp runs
        its own loop, and the compiler's unrolled main loop + remainder only lines the rows up part
        of the time. So this is a lower bound, measured 0.9-2.3% below Nsight Compute; every other
        kernel and N is exact."""
        lo, ln, M = self._rowptr[:-1], self._lens, self.M
        per_elem = int(ln.sum())
        a, b = np.arange(0, M - 1), np.arange(1, M)
        pair = (a % g) != (g - 1)  # neighbours inside the same warp
        a, b = a[pair], b[pair]
        la, lb = ln[a], ln[b]
        m = np.minimum(la, lb)
        shared = np.zeros(a.size, dtype=np.int64)
        small = la < 8
        for k in range(7):
            ok = small & (k < m)
            shared += (ok & ((lo[a] + k) // 8 == (lo[a] + la + k) // 8)).astype(np.int64)
        starts = np.arange(0, M, g)
        ends = np.minimum(starts + g, M)  # rows starts..ends-1
        rp = ((ends - 1) // 8 - starts // 8 + 1) + (ends // 8 - (starts + 1) // 8 + 1)
        return 2 * (per_elem - int(shared.sum())) + int(rp.sum())

    def load_sectors(self, kernel: str, cf: int, vec: int, sw: int, N: int, packed: bool = False) -> dict:
        width = 32 * cf * (vec if kernel == "crc" else 1)
        nb = -(-N // width)
        if packed and N < 32:  # the authors' naive kernel at N < 32 (see packed_naive_a)
            b = self.nnz * (-(-N // 8))
            a = self.packed_naive_a(32 // N)
            return {"a_sectors": a, "b_sectors": b, "sectors": a + b, "col_blocks": 1, "slice_bytes": self.K * N * 4.0}
        if kernel == "crc":
            a_block = 2 * self.tile_sectors + 2 * self.M + (self.M if sw else 0)
        else:
            a_block = 2 * self.nnz + 2 * self.M
        b = self.nnz * sum(-(-min(width, N - j) // 8) for j in range(0, N, width))  # = nnz*N/8 when 8 | N
        # Blocks run row-block-major (blockIdx.x = rows varies fastest), so all rows finish one column
        # block before the next starts: the B data being reused is a K x width column slice. When that
        # slice fits in L2, B comes from DRAM about once; wider slices (larger CF, VEC) spill.
        return {"a_sectors": nb * a_block, "b_sectors": b, "sectors": nb * a_block + b, "col_blocks": nb,
                "slice_bytes": self.K * min(width, N) * 4.0}

    def compulsory_dram_read(self, N: int) -> float:
        return (self.M + 1) * 4 + self.nnz * 8 + self.unique_cols * N * 4.0


@lru_cache(maxsize=None)
def _traffic(path: str) -> MatrixTraffic:
    return MatrixTraffic(path)


def find_matrix(data_root: str, name: str) -> str | None:
    for sub in ("", "gnn", "snap", "synth"):
        p = os.path.join(data_root, sub, f"{name}.csrbin")
        if os.path.exists(p):
            return p
    return None


def predict(matrix_path: str, variant: str, N: int) -> dict | None:
    pv = parse_variant(variant)
    if pv is None:
        return None
    t = _traffic(matrix_path)
    out = t.load_sectors(*pv, N=int(N), packed=(variant == "legacy0"))
    out["compulsory_read_bytes"] = t.compulsory_dram_read(int(N))
    return out


def validate(nc: pd.DataFrame, data_root: str) -> pd.DataFrame:
    """Model vs Nsight Compute for every profiled call of our or the authors' kernels."""
    rows = []
    for r in nc.to_dict("records"):  # (itertuples would rename the dotted metric columns)
        path = find_matrix(data_root, r["matrix"])
        if path is None:
            continue
        p = predict(path, r["variant"], r["N"])
        if p is None:
            continue
        meas = r.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", np.nan)
        dram = r.get("dram__bytes_op_read.sum", np.nan)
        rows.append({"matrix": r["matrix"], "variant": r["variant"], "N": int(r["N"]), "pred_sectors": p["sectors"],
                     "a_sectors": p["a_sectors"], "b_sectors": p["b_sectors"], "meas_sectors": meas,
                     "rel_err": (p["sectors"] - meas) / meas if meas and np.isfinite(meas) else np.nan,
                     "dram_read_bytes": dram, "compulsory_read_bytes": p["compulsory_read_bytes"],
                     "gather_bytes": p["b_sectors"] * 32.0, "slice_bytes": p["slice_bytes"]})
    return pd.DataFrame(rows)


def a_share(matrix_path: str, N: int) -> float:
    """Share of the CRC CF 1 load traffic that is A (row tiles + rowptr) rather than B gathers: what
    coarsening can remove. A cheap O(M) structural feature for the selector (I-14)."""
    p = _traffic(matrix_path).load_sectors("crc", 1, 1, 0, int(N))
    return p["a_sectors"] / p["sectors"] if p["sectors"] else np.nan
