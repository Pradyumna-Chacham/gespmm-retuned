#!/usr/bin/env python3
"""XC (D-221, test C): does CPU bf16 training pass the loss bar that the GPU bf16 GCN failed (D-197, O5g)?

  python torch_ext/cpu_bf16_gcn.py --out results/raw/XC/loss.csv [--graphs cora,citeseer,pubmed,amazon0601]
                                   [--hidden 64,256] [--seeds 0,1,2] [--epochs 200] [--modes f32,f32_coo,cpu_bf16,gpu_style_bf16]
  python torch_ext/cpu_bf16_gcn.py --synthetic --epochs 3 --seeds 0 --hidden 16 --out /tmp/xc.csv   (debug, no data files)

CPU only: it does not import the CUDA extension or gespmm_op. Same model and training as the loss-curve pass of
bench_gcn.py: 2-layer GCN relu(A (X W1)), A (h W2), nll_loss(log_softmax), Adam lr 0.01, random X / y / initial weights
drawn from a CPU torch.Generator with the seed (values differ from the GPU run; the bar is relative), the real graphs'
feature and class counts, A_hat = D^-1/2 (A+I) D^-1/2 from csrbin.py. A_hat is symmetric, so the SpMM backward is A @ dY.

Modes, each a torch.autograd.Function around torch.sparse.mm:
  f32              plain fp32, A as a CSR tensor
  f32_coo          fp32, A as a COO tensor (a second fp32 implementation: the CPU's own fp32 spread)
  cpu_bf16         B rounded to bf16 (round to nearest even) before the SpMM, fp32 accumulate, fp32 output; the backward
                   rounds dY the same way. This is what the CPU +bf16 kernels compute (cpu/spmm_cpu.hpp bf16_rounded).
  gpu_style_bf16   emulation of D-197: the forward runs under torch.autocast("cpu", bfloat16), the SpMM input and output
                   are bf16 (computed in fp32, returned as bf16), the backward likewise; loss in fp32.
Output CSV (plain, no comment line): graph,hidden,mode,seed,epoch,loss. Rewritten after every graph.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csrbin import gcn_normalize, read_csrbin  # noqa: E402

# (input feature width, classes) of the real datasets; other graphs use 128 / 16 (as bench_gcn.py)
DIMS = {"cora": (1433, 7), "citeseer": (3703, 6), "pubmed": (500, 3)}
WHERE = {"cora": "gnn", "citeseer": "gnn", "pubmed": "gnn"}
MODES = ("f32", "f32_coo", "cpu_bf16", "gpu_style_bf16")


def rnd_bf16(x: torch.Tensor) -> torch.Tensor:
    """x rounded to bf16 (nearest even), back in fp32."""
    return x.bfloat16().float()


class Spmm(torch.autograd.Function):
    """Y = A @ H with a mode-specific precision; A symmetric, so dH = A @ dY."""

    @staticmethod
    def forward(ctx, H, A, mode):
        ctx.A, ctx.mode = A, mode
        with torch.autocast("cpu", enabled=False):
            if mode == "cpu_bf16":
                return torch.sparse.mm(A, rnd_bf16(H))
            if mode == "gpu_style_bf16":
                return torch.sparse.mm(A, H.float()).bfloat16()
            return torch.sparse.mm(A, H)

    @staticmethod
    def backward(ctx, dY):
        A, mode = ctx.A, ctx.mode
        with torch.autocast("cpu", enabled=False):
            if mode == "cpu_bf16":
                g = torch.sparse.mm(A, rnd_bf16(dY))
            elif mode == "gpu_style_bf16":
                g = torch.sparse.mm(A, dY.float()).bfloat16()
            else:
                g = torch.sparse.mm(A, dY)
        return g, None, None


def to_torch(A_hat, coo: bool) -> torch.Tensor:
    if coo:
        c = A_hat.tocoo()
        idx = torch.from_numpy(np.vstack([c.row, c.col]).astype(np.int64))
        return torch.sparse_coo_tensor(idx, torch.from_numpy(c.data.astype(np.float32)), c.shape).coalesce()
    return torch.sparse_csr_tensor(torch.from_numpy(A_hat.indptr.astype(np.int64)), torch.from_numpy(A_hat.indices.astype(np.int64)),
                                   torch.from_numpy(A_hat.data.astype(np.float32)), size=A_hat.shape)


def make_inputs(seed, n, f_in, hidden, classes):
    """Random features, labels and initial weights from `seed` (CPU generator)."""
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(n, f_in, generator=gen)
    y = torch.randint(0, classes, (n,), generator=gen)
    W1 = torch.randn(f_in, hidden, generator=gen) * (1.0 / f_in ** 0.5)
    W2 = torch.randn(hidden, classes, generator=gen) * (1.0 / hidden ** 0.5)
    return X, y, W1, W2


def train(mode, A, X, y, W1_0, W2_0, epochs):
    """Per-epoch loss of `epochs` epochs of Adam (lr 0.01) from the given initial weights."""
    W1, W2 = W1_0.clone().requires_grad_(), W2_0.clone().requires_grad_()
    opt = torch.optim.Adam([W1, W2], lr=0.01)
    lowp = mode == "gpu_style_bf16"
    losses = []
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=lowp):
            h = F.relu(Spmm.apply(X @ W1, A, mode))
            out = Spmm.apply(h @ W2, A, mode)
        loss = F.nll_loss(F.log_softmax(out.float(), dim=1), y)  # loss in fp32, as autocast does on the GPU
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def synthetic(n=300, deg=6, seed=123):
    """Small random symmetric graph for debugging (no data files): returns (A_hat scipy CSR, f_in, classes)."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    r = rng.integers(0, n, n * deg)
    c = rng.integers(0, n, n * deg)
    a = sp.csr_matrix((np.ones(n * deg, np.float32), (r, c)), shape=(n, n))
    return gcn_normalize(a), 32, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/gespmm-data"))
    ap.add_argument("--graphs", default="cora,citeseer,pubmed,amazon0601", help="the O5g graphs (amazon0601 stood in for ogbn-arxiv)")
    ap.add_argument("--hidden", default="64,256")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--synthetic", action="store_true", help="debug: a small random symmetric graph instead of the data files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    modes = a.modes.split(",")
    rows = []
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads")

    def save():  # after every graph, so a time-out keeps the finished graphs
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write("graph,hidden,mode,seed,epoch,loss\n")
            f.writelines(f"{g},{h},{m},{s},{e},{v!r}\n" for g, h, m, s, e, v in rows)

    for name in ["synthetic"] if a.synthetic else a.graphs.split(","):
        if a.synthetic:
            A_hat, f_in, classes = synthetic()
        else:
            sub = WHERE.get(name, "snap")
            A_hat = gcn_normalize(read_csrbin(os.path.join(a.data, sub, f"{name}.csrbin")))
            f_in, classes = DIMS.get(name, (128, 16))
        n = A_hat.shape[0]
        mats = {False: to_torch(A_hat, False)}
        if "f32_coo" in modes:
            mats[True] = to_torch(A_hat, True)
        for hidden in map(int, a.hidden.split(",")):
            for seed in seeds:
                X, y, W1, W2 = make_inputs(seed, n, f_in, hidden, classes)
                for mode in modes:
                    t0 = time.time()
                    curve = train(mode, mats[mode == "f32_coo"], X, y, W1, W2, a.epochs)
                    rows += [(name, hidden, mode, seed, i + 1, v) for i, v in enumerate(curve)]
                    print(f"{name:12s} h={hidden:<4d} {mode:15s} seed {seed}: loss {curve[0]:.5f} -> {curve[-1]:.5f} ({time.time() - t0:.1f} s)", flush=True)
        save()
        mats = X = y = W1 = W2 = None
    save()
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
