#!/usr/bin/env python3
"""End-to-end relevance (experiment X11): a 2-layer GCN (Kipf & Welling) trained with four
aggregation backends, timed per training epoch and per aggregation call.

  python torch_ext/bench_gcn.py --out results/raw/X11/torch_gcn.csv [--graphs cora,citeseer,pubmed,grid_d16_cov1]

Backends: ours with the learned selector, ours at the paper's CF 2 / RPB 8 / VEC 1, ours with merge path, and
torch.sparse.mm on a CSR tensor (cuSPARSE). The adjacency is A_hat = D^-1/2 (A+I) D^-1/2 of each
graph's structure. Node features and labels are random with the real datasets' dimensions: our
graph files hold only the structure, and timing does not depend on feature values. Before timing,
every backend's first-epoch loss and gradients must match the torch baseline.

External baselines (G9, docs/review/GPU.md), not in the default --backends; pass them via --backends:
  dgl          DGL dgl.ops.u_mul_e_sum on a DGLGraph (needs the DGL env: g9_dgl_env, torch 2.4 + dgl 2.4.0)
  pyg_sparse   torch_sparse SparseTensor.matmul, the fused CSR SpMM behind PyG GCNConv with a SparseTensor adjacency
               (needs the PyG env: g9_pyg_env, with torch_sparse built)
  pyg_scatter  PyG default edge_index path: scatter(H[src] * w, dst, reduce="sum") (needs torch_geometric)
Library objects are built once per graph, only if requested. A backend whose import fails prints one
"<backend>: skipped (<error>)" line and is skipped for the whole run. They go through the same correctness gate.

--precision f32|f16|bf16 (default f32) applies to our backends only: the forward of each epoch runs under
torch.autocast("cuda", dtype), so X @ W yields the low-precision H that our SpMM consumes and returns (the op keeps the
dtype; its backward runs in it too). There are no explicit casts around the SpMM. Weights, loss and optimizer stay fp32
(autocast's own rules); the other backends (torch_sparse reference, external libraries) run fp32 outside autocast.
f16 training uses a GradScaler (loss scaling; scaler.step unscales the gradients before the gate reads them).
Every row has a `precision` column (the precision that backend ran in). The first-epoch gate for a lowp row is loss
relative error <= 1e-2 only; gate_loss_err and gate_grad_err (worst of W1 / W2 gradient max-abs error relative to its
reference maximum) are recorded for every row, the gradient error no longer gates lowp rows. fp32 rows keep the strict gate.
--seeds 0,1,2 (default 0): the loss-curve pass repeats per seed (X, y and the initial weights drawn from that seed) for every
backend that runs; the timing and the gate use the first seed. The loss-curve file gains a trailing `seed` column.
--loss-curve PATH: after the timed epochs of each (graph, hidden, backend), train --epochs more epochs untimed from the
same initial weights as the gate and append `graph,hidden,backend,precision,epoch,loss,seed` rows to PATH (truncated at start).

Extra CSV columns: lib_version (library version string), agg2_ms_med (median aggregation time at width
`classes`, 100 reps / 10 warmup, like agg_ms_med at width `hidden`), and spmm_share, an ESTIMATE of SpMM's share of
epoch time: 2 * (agg_ms_med + agg2_ms_med) / epoch_ms_med. Per epoch there are 2 forward aggregations (widths
hidden and classes) and 2 backward ones of the same cost (A_hat is symmetric), hence the factor 2.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import socket
import subprocess
import sys
import types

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


CONFIG = {"ours_auto": "auto", "ours_hybrid": "hybrid", "ours_selector": "selector", "ours_rulebook": "rulebook", "ours_paper": "paper", "ours_merge": "merge",
          "ours_merge_c1v1": _merge_wide(1, 4, 1), "ours_merge_c1v2": _merge_wide(1, 2, 2),
          "ours_merge_c1v4": _merge_wide(1, 4, 4)}
BACKENDS = "torch_sparse,ours_auto,ours_selector,ours_paper,ours_merge"


def resolve(backend, n):
    c = CONFIG[backend]
    return c(n) if callable(c) else c
WHERE = {"cora": "gnn", "citeseer": "gnn", "pubmed": "gnn"}


EXTERNAL = ("dgl", "pyg_sparse", "pyg_scatter")


def lib_version(backend):
    """Version string of the library behind a backend ('' for our kernels); import errors propagate."""
    if backend == "dgl":
        import dgl
        return f"dgl {dgl.__version__}"
    if backend == "pyg_sparse":
        import torch_geometric
        import torch_sparse
        return f"torch_sparse {torch_sparse.__version__} / pyg {torch_geometric.__version__}"
    if backend == "pyg_scatter":
        import torch_geometric
        return f"pyg {torch_geometric.__version__}"
    if backend == "torch_sparse":
        return f"torch {torch.__version__}"
    return ""


def build_ctx(g, A_torch, A_hat, backends):
    """Context for aggregate(): g, A_torch, plus per-graph library objects for the requested external backends."""
    ctx = types.SimpleNamespace(g=g, A_torch=A_torch, dg=None, S=None, src=None, dst=None, w=None, dtype=None)
    if not any(b in EXTERNAL for b in backends):
        return ctx
    coo = A_hat.tocoo()
    ctx.src = torch.from_numpy(coo.col.astype(np.int64)).cuda()   # column = source node
    ctx.dst = torch.from_numpy(coo.row.astype(np.int64)).cuda()   # row = destination node
    ctx.w = torch.from_numpy(coo.data.astype(np.float32)).cuda()
    n = A_hat.shape[0]
    if "dgl" in backends:
        import dgl
        dg = dgl.graph((ctx.src, ctx.dst), num_nodes=n, device="cuda")
        dg = dg.formats(["csc", "csr", "coo"])
        dg.create_formats_()  # materialise every format now so it is not timed
        ctx.dg = dg
    if "pyg_sparse" in backends:
        from torch_sparse import SparseTensor
        csr = A_hat.tocsr()
        ctx.S = SparseTensor(rowptr=torch.from_numpy(csr.indptr.astype(np.int64)).cuda(),
                             col=torch.from_numpy(csr.indices.astype(np.int64)).cuda(),
                             value=torch.from_numpy(csr.data.astype(np.float32)).cuda(), sparse_sizes=(n, n))
    return ctx


def aggregate(backend, ctx, H):
    if backend == "torch_sparse":
        return torch.sparse.mm(ctx.A_torch, H)
    if backend == "dgl":
        import dgl
        return dgl.ops.u_mul_e_sum(ctx.dg, H, ctx.w)
    if backend == "pyg_sparse":
        return ctx.S.matmul(H)
    if backend == "pyg_scatter":
        from torch_geometric.utils import scatter
        return scatter(H[ctx.src] * ctx.w.unsqueeze(1), ctx.dst, dim=0, dim_size=H.shape[0], reduce="sum")
    # under autocast H is already 2-byte (the output of X @ W); the op returns H's dtype, no casts here
    return spmm(ctx.g, H, resolve(backend, H.shape[1]))


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda")
    except AttributeError:  # older torch
        return torch.cuda.amp.GradScaler()


def epoch_fn(backend, ctx, X, y, W1, W2, opt):
    dtype = ctx.dtype  # None = fp32; else our backend runs the forward under autocast in this dtype
    scaler = make_scaler() if dtype is torch.float16 else None

    def run():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            h = F.relu(aggregate(backend, ctx, X @ W1))
            out = aggregate(backend, ctx, h @ W2)
            # autocast runs log_softmax and nll_loss in fp32; dY reaching our backward is in `dtype`
            loss = F.nll_loss(F.log_softmax(out, dim=1), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)  # unscales W.grad in place (the step is skipped on inf / nan)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss
    return run


PRECISIONS = {"f32": None, "f16": torch.float16, "bf16": torch.bfloat16}


def eff_precision(backend, prec):
    """The precision a backend actually runs in: only our kernels honour --precision."""
    return prec if backend in CONFIG else "f32"


def train_curve(backend, ctx, X, y, W1_0, W2_0, epochs):
    """Per-epoch loss of `epochs` untimed epochs from the gate's initial weights."""
    W1, W2 = W1_0.clone().requires_grad_(), W2_0.clone().requires_grad_()
    step = epoch_fn(backend, ctx, X, y, W1, W2, torch.optim.Adam([W1, W2], lr=0.01))
    return [step().item() for _ in range(epochs)]


def make_inputs(seed, n, f_in, hidden, classes):
    """Random features, labels and initial weights from `seed` (seed 0 reproduces the old single-seed draws)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    X = torch.randn(n, f_in, device="cuda", generator=gen)
    y = torch.randint(0, classes, (n,), device="cuda", generator=gen)
    W1_0 = torch.randn(f_in, hidden, device="cuda", generator=gen) * (1.0 / f_in ** 0.5)
    W2_0 = torch.randn(hidden, classes, device="cuda", generator=gen) * (1.0 / hidden ** 0.5)
    return X, y, W1_0, W2_0, gen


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
    ap.add_argument("--precision", default="f32", choices=list(PRECISIONS), help="feature precision of our backends (default f32)")
    ap.add_argument("--loss-curve", default=None, metavar="PATH", help="append per-epoch training loss of every run to PATH (CSV)")
    ap.add_argument("--seeds", default="0", help="comma-separated seeds for the loss-curve pass (timing and gate use the first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    dev = torch.cuda.get_device_name()
    rows = []
    prec = a.precision
    seeds = [int(x) for x in a.seeds.split(",")]
    lowp = prec != "f32"
    if a.loss_curve:
        os.makedirs(os.path.dirname(os.path.abspath(a.loss_curve)), exist_ok=True)
        with open(a.loss_curve, "w") as f:
            f.write("graph,hidden,backend,precision,epoch,loss,seed\n")
    want = [b for b in a.backends.split(",") if b != "torch_sparse"]
    versions = {"torch_sparse": lib_version("torch_sparse")}
    skipped = set()
    for b in want:
        try:
            versions[b] = lib_version(b)
        except ImportError as ex:
            print(f"{b}: skipped ({ex})")
            skipped.add(b)
    want = [b for b in want if b not in skipped]
    import gc
    import pandas as pd

    def is_oom(ex):
        return isinstance(ex, torch.cuda.OutOfMemoryError) or "out of memory" in str(ex).lower()

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def save():  # after every graph, so a later crash or time-out keeps the finished graphs
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)

    for name in a.graphs.split(","):
        g = A_torch = ctx = X = y = W1_0 = W2_0 = H2 = H1 = step = None
        free()  # the previous graph's tensors go before the next one is allocated (peak = one graph, not two)
        sub = WHERE.get(name, "snap" if not name.startswith(("grid_", "size_", "rmat_", "paper_er_")) else "synth")
        A_hat = gcn_normalize(read_csrbin(os.path.join(a.data, sub, f"{name}.csrbin")))
        f_in, classes = DIMS.get(name, (128, 16))
        n = A_hat.shape[0]
        try:
            g = Graph.from_scipy(A_hat)
            A_torch = g.torch_csr()
            ctx = build_ctx(g, A_torch, A_hat, want)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as ex:
            if not is_oom(ex):
                raise
            print(f"{name}: out of memory while building the graph; skipped")
            rows.append({"graph": name, "backend": "setup", "precision": prec, "correct": "", "status": "oom"})
            save()
            continue
        for hidden in map(int, a.hidden.split(",")):
            X = y = W1_0 = W2_0 = H2 = H1 = step = None
            free()
            try:
                X, y, W1_0, W2_0, gen = make_inputs(seeds[0], n, f_in, hidden, classes)
                H2 = torch.randn(n, classes, device="cuda", generator=gen)  # width-`classes` aggregation input
            except (torch.cuda.OutOfMemoryError, RuntimeError) as ex:
                if not is_oom(ex):
                    raise
                print(f"{name} h={hidden}: out of memory while allocating the inputs; skipped")
                rows.append({"graph": name, "hidden": hidden, "backend": "setup", "precision": prec, "correct": "", "status": "oom"})
                continue
            ref = None
            for backend in ["torch_sparse"] + want:
                try:
                    W1, W2 = W1_0.clone().requires_grad_(), W2_0.clone().requires_grad_()
                    opt = torch.optim.Adam([W1, W2], lr=0.01)
                    bprec = eff_precision(backend, prec)
                    ctx.dtype = PRECISIONS[bprec]
                    step = epoch_fn(backend, ctx, X, y, W1, W2, opt)
                    loss = step()  # correctness gate: first epoch must match the torch baseline
                    check = (loss.item(), W1.grad.clone(), W2.grad.clone())
                    if ref is None:
                        ref = check
                        gate_loss_err = gate_grad_err = 0.0
                    else:
                        gate_loss_err = abs(check[0] - ref[0]) / max(1.0, abs(ref[0]))
                        gate_grad_err = max(((check[i] - ref[i]).abs().max() / ref[i].abs().max().clamp_min(1e-30)).item()
                                            for i in (1, 2))  # max-abs error relative to max|reference gradient|
                        if bprec == "f32":
                            ok = (abs(check[0] - ref[0]) <= 1e-4 * max(1.0, abs(ref[0]))
                                  and torch.allclose(check[1], ref[1], rtol=1e-3, atol=1e-5)
                                  and torch.allclose(check[2], ref[2], rtol=1e-3, atol=1e-5))
                        else:  # lowp: loss only (gate_grad_err is recorded, not gated: fp16 gradients underflow on large graphs)
                            ok = gate_loss_err <= 1e-2
                        if not ok:
                            print(f"{name} h={hidden} {backend}: MISMATCH vs torch_sparse; not timed")
                            rows.append({"graph": name, "hidden": hidden, "backend": backend, "precision": bprec, "correct": 0,
                                         "gate_loss_err": gate_loss_err, "gate_grad_err": gate_grad_err})
                            continue
                    ep = time_calls(step, a.epochs, a.warmup)
                    with torch.no_grad(), torch.autocast("cuda", dtype=ctx.dtype, enabled=ctx.dtype is not None):
                        H1 = (X @ W1_0).contiguous()  # autocast output: 2-byte for lowp
                        H2b = (F.relu(H1) @ W2_0).contiguous() if ctx.dtype is not None else H2
                    ag = time_calls(lambda: aggregate(backend, ctx, H1), 100, 10)
                    ag2 = time_calls(lambda: aggregate(backend, ctx, H2b), 100, 10)
                    H2b = None
                    if a.loss_curve:
                        for sd in seeds:
                            if sd == seeds[0]:
                                inp = (X, y, W1_0, W2_0)
                            else:
                                inp = make_inputs(sd, n, f_in, hidden, classes)[:4]
                            curve = train_curve(backend, ctx, *inp, a.epochs)
                            inp = None
                            with open(a.loss_curve, "a") as f:
                                f.writelines(f"{name},{hidden},{backend},{bprec},{i + 1},{v!r},{sd}\n" for i, v in enumerate(curve))
                    cfg = (g.A.config(hidden, resolve(backend, hidden), bprec != "f32", bprec == "bf16")
                           if backend != "torch_sparse" and backend not in EXTERNAL else ("", "", "", "", ""))
                    rows.append({"ts": f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S}", "host": socket.gethostname(), "device": dev,
                                 "exp_id": a.exp, "git_commit": commit, "torch": torch.__version__, "graph": name, "nodes": n,
                                 "nnz": A_hat.nnz, "f_in": f_in, "hidden": hidden, "classes": classes, "backend": backend,
                                 "cf": cfg[0], "rpb": cfg[1], "vec": cfg[2], "sub": cfg[3], "items": cfg[4], "correct": 1,
                                 "epoch_ms_med": float(np.median(ep)), "epoch_ms_p10": float(np.percentile(ep, 10)),
                                 "epoch_ms_p90": float(np.percentile(ep, 90)), "agg_ms_med": float(np.median(ag)),
                                 "agg_ms_min": float(ag.min()), "first_loss": check[0],
                                 "lib_version": versions.get(backend, ""), "precision": bprec,
                                 "gate_loss_err": gate_loss_err, "gate_grad_err": gate_grad_err, "agg2_ms_med": float(np.median(ag2)),
                                 "spmm_share": 2 * (float(np.median(ag)) + float(np.median(ag2))) / float(np.median(ep)),
                                 "status": "ok"})
                except (torch.cuda.OutOfMemoryError, RuntimeError) as ex:
                    if not is_oom(ex):
                        raise  # only allocation failures (torch's or our extension's CUDA_OK message) are recorded
                    # large graphs at hidden 256 (e.g. the H[src] gather of pyg_scatter) exceed 16 GB: record, move on
                    print(f"{name} h={hidden} {backend}: out of memory")
                    rows.append({"graph": name, "hidden": hidden, "backend": backend, "precision": eff_precision(backend, prec),
                                 "correct": "", "status": "oom"})
                    step = H1 = None
                    free()
                    if backend == "torch_sparse":
                        break  # no reference for this (graph, hidden)
                    continue
                print(f"{name:14s} h={hidden:<4d} {backend:16s} epoch {np.median(ep):7.3f} ms  aggregation {np.median(ag):7.4f} ms")
                step = H1 = None  # the previous backend's autograd state and buffers go before the next one runs
                free()
        save()
    save()
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
