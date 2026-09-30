#!/usr/bin/env python3
"""Max aggregation (Could item I-16): out[i, j] = max over row i's nonzeros of a_ik * X[k, j], the
GraphSAGE max-pooling pattern. cuSPARSE has no max-SpMM, so the realistic baseline is what PyTorch
(and PyTorch Geometric) do: gather one message per edge, then scatter_reduce(amax). That builds an
nnz x N intermediate; our kernel reduces in registers with the same CRC tiling as the sum.

  python torch_ext/bench_max.py --out results/raw/X11/maxagg.csv [--graphs cora,pubmed,...] [--widths 16,64,256]

Every (graph, width) is checked against the baseline before timing, forward and gradient. Two passes
are timed: "fwd" (inference) and "fwd+bwd" (one training step's aggregation, gradient to X). Output:
one row per (graph, width, pass, backend) with median time and peak extra GPU memory.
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


def checked(check, name: str, n: int, what: str) -> bool | None:
    """True / False from `check`, or None when the baseline runs out of memory (nnz x N messages)."""
    try:
        ok = bool(check())
    except torch.cuda.OutOfMemoryError:
        print(f"{name} N={n}: baseline {what} out of memory (nnz x N intermediate), timing ours only")
        ok = None
    torch.cuda.empty_cache()
    if ok is False:
        print(f"{name} N={n}: {what} MISMATCH, not timed")
    return ok


def grads_agree(g, Xg, dY, ours_step, torch_step, v, c, r, X, name: str, n: int) -> bool:
    """Our dX vs autograd through scatter_reduce(amax). Each dX[k, j] sums a_ik dY[i, j] over the rows
    whose maximum edge is (i, k), in an order that differs between our atomics and PyTorch, so the
    tolerance scales with the sum of the terms' magnitudes, bounded by (|A|^T |dY|)[k, j]."""
    ours_step()
    mine = Xg.grad.clone()
    torch_step()
    ref = Xg.grad
    Xg.grad = None
    at = torch.sparse_csr_tensor(g.AT.rowptr, g.AT.colind, g.AT.val.abs(), (g.AT.M, g.AT.K), check_invariants=False)
    scale = torch.sparse.mm(at, dY.abs())
    diff = (mine - ref).abs()
    over = diff > 1e-5 * scale + 1e-6
    if not over.any():
        return True
    rel = (diff / (scale + 1e-30)).max().item()
    msg = f"{name} N={n}: gradient: {int(over.sum())} of {over.numel()} entries off, max |diff| {diff.max().item():.3e}, max |diff| / scale {rel:.3e}"
    try:  # outputs whose maximum is shared by 2+ edges: the two tie rules then legitimately differ
        with torch.no_grad():
            out = torch.zeros(g.A.M, n, device="cuda").scatter_reduce(0, r[:, None].expand(-1, n), v[:, None] * X[c], "amax", include_self=False)
            hits = torch.zeros(g.A.M, n, device="cuda").index_add_(0, r, ((v[:, None] * X[c]) == out[r]).float())
        msg += f", outputs with tied maxima {int((hits > 1).sum())}"
    except torch.cuda.OutOfMemoryError:
        msg += ", tie count skipped (out of memory)"
    print(msg)
    return False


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
            Xg = X.clone().requires_grad_()
            dY = torch.randn(A.shape[0], n, device="cuda")
            idx = r[:, None].expand(-1, n)

            def torch_fwd(x=X):
                return torch.zeros(A.shape[0], n, device="cuda").scatter_reduce(0, idx, v[:, None] * x[c], "amax", include_self=False)

            def ours_fwd(x=X):
                return spmm(g, x, "selector", reduce="max")

            def train(fwd):  # one training step's aggregation: forward, then backward to X
                def step():
                    Xg.grad = None
                    fwd(Xg).backward(dY)
                return step

            ok_fwd = checked(lambda: torch.allclose(ours_fwd(), torch_fwd(), rtol=1e-6, atol=1e-7), name, n, "forward")
            ok_bwd = checked(lambda: grads_agree(g, Xg, dY, train(ours_fwd), train(torch_fwd), v, c, r, X, name, n), name, n,
                             "training step") if ok_fwd is not False else False
            bad += (ok_fwd is False) + (ok_bwd is False)
            for pas, backend, fn in (("fwd", "ours_max", ours_fwd), ("fwd", "torch_scatter_amax", torch_fwd),
                                     ("fwd+bwd", "ours_max", train(ours_fwd)), ("fwd+bwd", "torch_scatter_amax", train(torch_fwd))):
                ok = ok_fwd if pas == "fwd" else ok_bwd
                t, peak, status = float("nan"), float("nan"), "ok"
                if ok is False:  # a mismatch is never timed
                    continue
                if backend == "torch_scatter_amax" and ok is None:
                    status = "oom"
                else:
                    try:
                        t, peak = timed(fn)
                    except torch.cuda.OutOfMemoryError:
                        status = "oom"
                        torch.cuda.empty_cache()
                rows.append({"ts": dt.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
                             "device": torch.cuda.get_device_name(), "exp_id": a.exp, "git_commit": commit,
                             "torch": torch.__version__, "graph": name, "nodes": A.shape[0], "nnz": A.nnz, "N": n,
                             "pass": pas, "backend": backend, "status": status, "ms_med": t, "peak_extra_mb": peak})
                print(f"{name:14s} N={n:4d} {pas:8s} {backend:20s} {t:9.3f} ms  +{peak:8.1f} MB")
            Xg.grad = None
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} rows -> {a.out}" + (f"; {bad} MISMATCHES" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
