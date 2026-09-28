#!/usr/bin/env python3
"""Correctness of the PyTorch op against torch's own sparse matmul (cuSPARSE):
forward and backward, selector / paper / explicit configs, awkward N, empty rows, a real graph.
Run on a GPU node:  python torch_ext/test_op.py [--data ~/gespmm-data]"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csrbin import gcn_normalize, read_csrbin  # noqa: E402
from gespmm_op import Graph, spmm  # noqa: E402

failures = 0


def close(a, b, what, rtol=1e-4, atol=1e-5):
    global failures
    ok = torch.allclose(a, b, rtol=rtol, atol=atol)
    err = (a - b).abs().max().item()
    print(f"  {'ok  ' if ok else 'FAIL'} {what}: max abs err {err:.2e}")
    failures += not ok


def check(name, A: sp.csr_matrix, Ns, configs):
    g = Graph.from_scipy(A)
    ref = g.torch_csr()
    print(f"{name}: {A.shape[0]}x{A.shape[1]}, nnz {A.nnz}")
    for N in Ns:
        X = torch.randn(A.shape[1], N, device="cuda", requires_grad=True)
        want = torch.sparse.mm(ref, X)
        dY = torch.randn_like(want)
        (gx_ref,) = torch.autograd.grad(want, X, dY)
        for cfg in configs:
            got = spmm(g, X, cfg)
            (gx,) = torch.autograd.grad(got, X, dY)
            close(got, want.detach(), f"N={N} {cfg} forward")
            close(gx, gx_ref, f"N={N} {cfg} backward (A^T)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/gespmm-data"))
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    configs = ["selector", "paper", (1, 1, 4), (4, 16, 1), (8, 2, 2)]
    # rectangular, empty rows, one long row
    A = sp.random(300, 500, density=0.02, format="csr", random_state=1, dtype=np.float32)
    A = sp.vstack([A, sp.csr_matrix((5, 500), dtype=np.float32), sp.csr_matrix(rng.random((1, 500)).astype(np.float32))]).tocsr()
    check("random rectangular", A, [1, 7, 16, 33, 64, 100, 256], configs)
    cora = os.path.join(a.data, "gnn", "cora.csrbin")
    if os.path.exists(cora):
        check("Cora (GCN-normalised)", gcn_normalize(read_csrbin(cora)), [7, 16, 64, 256], configs)
    print("all passed" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
