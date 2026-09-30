#!/usr/bin/env python3
"""Max aggregation (Could item I-16): out[i, j] = max over row i's nonzeros of a_ik * X[k, j], the
GraphSAGE max-pooling pattern. cuSPARSE has no max-SpMM, so the realistic baseline is what PyTorch
(and PyTorch Geometric) do: gather one message per edge, then scatter_reduce(amax). That builds an
nnz x N intermediate; our kernel reduces in registers with the same CRC tiling as the sum.

  python torch_ext/bench_max.py --out results/raw/X11/maxagg.csv [--graphs cora,pubmed,...] [--widths 16,64,256]

Every (graph, width) is checked against the baseline before timing. Output: one row per
(graph, width, backend) with median time and peak extra GPU memory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csrbin import read_csrbin  # noqa: E402
from gespmm_op import Graph, spmm  # noqa: E402


def find(data: str, name: str) -> str | None:
    for sub in ("gnn", "snap", "synth"):
        p = os.path.join(data, sub, f"{name}.csrbin")
        if os.path.exists(p):
            return p
    return None


def timed(fn, reps: int = 20, warmup: int = 5) -> tuple[float, float]:
    """Median ms per call, and peak memory above the starting point (MB) during one call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts)), peak


def main() -> int:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/gespmm-data"))
    ap.add_argument("--graphs", default="cora,citeseer,pubmed,web-Google,roadNet-CA,com-Amazon")
    ap.add_argument("--widths", default="16,64,256")
    ap.add_argument("--exp", default="X11")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    torch.manual_seed(0)
    rows, bad = [], 0
    for name in a.graphs.split(","):
        path = find(a.data, name)
        if path is None:
            print(f"missing {name}, skipped")
            continue
        A = read_csrbin(path)
        g = Graph.from_scipy(A)
        r = torch.repeat_interleave(torch.arange(A.shape[0], device="cuda"), torch.as_tensor(np.diff(A.indptr), device="cuda"))
        c = torch.as_tensor(A.indices, device="cuda", dtype=torch.long)
        v = torch.as_tensor(A.data, device="cuda", dtype=torch.float32)
        for n in (int(x) for x in a.widths.split(",")):
            X = torch.randn(A.shape[1], n, device="cuda")
            idx = r[:, None].expand(-1, n)

            def torch_max():
                return torch.zeros(A.shape[0], n, device="cuda").scatter_reduce(0, idx, v[:, None] * X[c], "amax", include_self=False)

            def ours():
                return spmm(g, X, "selector", reduce="max")

            try:
                ok = torch.allclose(ours(), torch_max(), rtol=1e-6, atol=1e-7)
            except torch.cuda.OutOfMemoryError:
                print(f"{name} N={n}: baseline out of memory (nnz x N intermediate), timing ours only")
                ok = None
                torch.cuda.empty_cache()
            if ok is False:
                bad += 1
                print(f"{name} N={n}: MISMATCH, not timed")
                continue
            for backend, fn in (("ours_max", ours), ("torch_scatter_amax", torch_max)):
                if backend == "torch_scatter_amax" and ok is None:
                    t, peak, status = float("nan"), float("nan"), "oom"
                else:
                    t, peak = timed(fn)
                    status = "ok"
                rows.append({"ts": dt.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
                             "device": torch.cuda.get_device_name(), "exp_id": a.exp, "git_commit": commit,
                             "torch": torch.__version__, "graph": name, "nodes": A.shape[0], "nnz": A.nnz, "N": n,
                             "backend": backend, "status": status, "ms_med": t, "peak_extra_mb": peak})
                print(f"{name:14s} N={n:4d} {backend:20s} {t:9.3f} ms  +{peak:8.1f} MB")
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} rows -> {a.out}" + (f"; {bad} MISMATCHES" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
