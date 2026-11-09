#!/usr/bin/env python3
"""End-to-end relevance (experiment X11): a 2-layer GCN (Kipf & Welling) trained with four
aggregation backends, timed per training epoch and per aggregation call.

  python torch_ext/bench_gcn.py --out results/raw/X11/torch_gcn.csv [--graphs cora,citeseer,pubmed,grid_d16_cov1]

Backends: ours with the learned selector, ours at the paper's CF 2 / RPB 8 / VEC 1, ours with merge path, and
torch.sparse.mm on a CSR tensor (cuSPARSE). The adjacency is A_hat = D^-1/2 (A+I) D^-1/2 of each
graph's structure. Node features and labels are random with the real datasets' dimensions: our
graph files hold only the structure, and timing does not depend on feature values. Before timing,
every backend's first-epoch loss and gradients must match the torch baseline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csrbin import gcn_normalize, read_csrbin  # noqa: E402
from gespmm_op import Graph, merge_config, spmm  # noqa: E402

# (input feature width, classes) of the real datasets; synthetic graphs use 128 / 16
DIMS = {"cora": (1433, 7), "citeseer": (3703, 6), "pubmed": (500, 3)}


def _merge_wide(cf, rpb, vec):
    """merge_config at N <= 32; at wider N, (cf, rpb, vec) at SUB 32, items 32 (the D-171 CF 1 check)."""
    return lambda n: merge_config(n) if n <= 32 else (cf, rpb, vec, 32, 32)


CONFIG = {"ours_auto": "auto", "ours_selector": "selector", "ours_rulebook": "rulebook", "ours_paper": "paper", "ours_merge": "merge",
          "ours_merge_c1v1": _merge_wide(1, 4, 1), "ours_merge_c1v2": _merge_wide(1, 2, 2),
          "ours_merge_c1v4": _merge_wide(1, 4, 4)}
BACKENDS = "torch_sparse,ours_auto,ours_selector,ours_paper,ours_merge"


def resolve(backend, n):
    c = CONFIG[backend]
    return c(n) if callable(c) else c
WHERE = {"cora": "gnn", "citeseer": "gnn", "pubmed": "gnn"}


def aggregate(backend, g, A_torch, H):
    if backend == "torch_sparse":
        return torch.sparse.mm(A_torch, H)
    return spmm(g, H, resolve(backend, H.shape[1]))


def epoch_fn(backend, g, A_torch, X, y, W1, W2, opt):
    def run():
        opt.zero_grad(set_to_none=True)
        h = F.relu(aggregate(backend, g, A_torch, X @ W1))
        out = aggregate(backend, g, A_torch, h @ W2)
        loss = F.nll_loss(F.log_softmax(out, dim=1), y)
        loss.backward()
        opt.step()
        return loss
    return run


def time_calls(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return np.array(ts)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/gespmm-data"))
    ap.add_argument("--graphs", default="cora,citeseer,pubmed,grid_d16_cov1")
    ap.add_argument("--hidden", default="16,64,256")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--backends", default=BACKENDS, help="torch_sparse always runs first, as the reference")
    ap.add_argument("--exp", default="X11")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    dev = torch.cuda.get_device_name()
    rows = []
    for name in a.graphs.split(","):
        sub = WHERE.get(name, "snap" if not name.startswith(("grid_", "size_", "rmat_", "paper_er_")) else "synth")
        A_hat = gcn_normalize(read_csrbin(os.path.join(a.data, sub, f"{name}.csrbin")))
        g = Graph.from_scipy(A_hat)
        A_torch = g.torch_csr()
        f_in, classes = DIMS.get(name, (128, 16))
        n = A_hat.shape[0]
        for hidden in map(int, a.hidden.split(",")):
            gen = torch.Generator(device="cuda").manual_seed(0)
            X = torch.randn(n, f_in, device="cuda", generator=gen)
            y = torch.randint(0, classes, (n,), device="cuda", generator=gen)
            W1_0 = torch.randn(f_in, hidden, device="cuda", generator=gen) * (1.0 / f_in ** 0.5)
            W2_0 = torch.randn(hidden, classes, device="cuda", generator=gen) * (1.0 / hidden ** 0.5)
            ref = None
            for backend in ["torch_sparse"] + [b for b in a.backends.split(",") if b != "torch_sparse"]:
                W1, W2 = W1_0.clone().requires_grad_(), W2_0.clone().requires_grad_()
                opt = torch.optim.Adam([W1, W2], lr=0.01)
                step = epoch_fn(backend, g, A_torch, X, y, W1, W2, opt)
                loss = step()  # correctness gate: first epoch must match the torch baseline
                check = (loss.item(), W1.grad.clone(), W2.grad.clone())
                if ref is None:
                    ref = check
                else:
                    ok = (abs(check[0] - ref[0]) <= 1e-4 * max(1.0, abs(ref[0]))
                          and torch.allclose(check[1], ref[1], rtol=1e-3, atol=1e-5)
                          and torch.allclose(check[2], ref[2], rtol=1e-3, atol=1e-5))
                    if not ok:
                        print(f"{name} h={hidden} {backend}: MISMATCH vs torch_sparse; not timed")
                        rows.append({"graph": name, "hidden": hidden, "backend": backend, "correct": 0})
                        continue
                ep = time_calls(step, a.epochs, a.warmup)
                H1 = (X @ W1_0).contiguous()
                ag = time_calls(lambda: aggregate(backend, g, A_torch, H1), 100, 10)
                cfg = g.A.config(hidden, resolve(backend, hidden)) if backend != "torch_sparse" else ("", "", "", "", "")
                rows.append({"ts": f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S}", "host": socket.gethostname(), "device": dev,
                             "exp_id": a.exp, "git_commit": commit, "torch": torch.__version__, "graph": name, "nodes": n,
                             "nnz": A_hat.nnz, "f_in": f_in, "hidden": hidden, "classes": classes, "backend": backend,
                             "cf": cfg[0], "rpb": cfg[1], "vec": cfg[2], "sub": cfg[3], "items": cfg[4], "correct": 1,
                             "epoch_ms_med": float(np.median(ep)), "epoch_ms_p10": float(np.percentile(ep, 10)),
                             "epoch_ms_p90": float(np.percentile(ep, 90)), "agg_ms_med": float(np.median(ag)),
                             "agg_ms_min": float(ag.min()), "first_loss": check[0]})
                print(f"{name:14s} h={hidden:<4d} {backend:16s} epoch {np.median(ep):7.3f} ms  aggregation {np.median(ag):7.4f} ms")
    import pandas as pd
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
