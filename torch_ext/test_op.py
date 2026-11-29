#!/usr/bin/env python3
"""Correctness of the PyTorch op against torch's own sparse matmul (cuSPARSE):
forward and backward, selector / paper / explicit configs, awkward N, empty rows, a real graph;
max aggregation against gather + scatter_reduce(amax), forward and backward;
float16 / bfloat16 features (row split and merge) against fp32 torch.sparse.mm on the rounded inputs, with
relative tolerance 3 * unit roundoff of sum |a b|.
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
from gespmm_op import HYBRID_K, HYBRID_ROUNDS, Graph, clamp_lowp, ext, spmm  # noqa: E402

failures = 0


def close(a, b, what, rtol=1e-4, atol=1e-5):
    global failures
    ok = torch.allclose(a, b, rtol=rtol, atol=atol)
    err = (a - b).abs().max().item()
    print(f"  {'ok  ' if ok else 'FAIL'} {what}: max abs err {err:.2e}")
    failures += not ok


def check(name, A: sp.csr_matrix, Ns, configs):
    global failures
    g = Graph.from_scipy(A)
    ref = g.torch_csr()
    print(f"{name}: {A.shape[0]}x{A.shape[1]}, nnz {A.nnz}")
    for N in Ns:
        X = torch.randn(A.shape[1], N, device="cuda", requires_grad=True)
        want = torch.sparse.mm(ref, X)
        dY = torch.randn_like(want)
        (gx_ref,) = torch.autograd.grad(want, X, dY)
        # max aggregation vs gather + scatter_reduce(amax), forward and backward (random X: no ties, so
        # "first maximum gets the gradient" and PyTorch's "split among ties" agree)
        rows = torch.repeat_interleave(torch.arange(A.shape[0], device="cuda"), torch.as_tensor(np.diff(A.indptr), device="cuda"))
        cols = torch.as_tensor(A.indices, device="cuda", dtype=torch.long)
        vals = torch.as_tensor(A.data, device="cuda", dtype=torch.float32)
        want_max = torch.zeros(A.shape[0], N, device="cuda").scatter_reduce(
            0, rows[:, None].expand(-1, N), vals[:, None] * X[cols], "amax", include_self=False)
        (gx_max_ref,) = torch.autograd.grad(want_max, X, dY)
        for cfg in ("selector", "rulebook", "auto", "paper", (1, 4, 4)):  # rulebook + max: its row split; auto: the selector's
            got = spmm(g, X, cfg, reduce="max")
            (gx,) = torch.autograd.grad(got, X, dY)
            close(got, want_max.detach(), f"N={N} {cfg} max aggregation", rtol=1e-6, atol=1e-7)
            close(gx, gx_max_ref, f"N={N} {cfg} max aggregation backward")
        for cfg in configs:
            got = spmm(g, X, cfg)
            (gx,) = torch.autograd.grad(got, X, dY)
            close(got, want.detach(), f"N={N} {cfg} forward")
            close(gx, gx_ref, f"N={N} {cfg} backward (A^T)")
            if isinstance(cfg, str) and cfg in ("merge", "rulebook", "auto") or (isinstance(cfg, tuple) and len(cfg) == 5):
                again = spmm(g, X, cfg)  # merge is deterministic: bitwise identical on a second run
                same = torch.equal(got, again)
                print(f"  {'ok  ' if same else 'FAIL'} N={N} {cfg} deterministic (second forward equal)")
                failures += not same
        r, why = g.A.rule(N), g.A.explain_rule(N)  # the rulebook binding: 10 ints and an explanation led by R1's verdict
        ok = len(r) == 10 and r[0] in (0, 2) and why.startswith("R1 merge" if r[0] == 2 else "R1 row split")
        print(f"  {'ok  ' if ok else 'FAIL'} N={N} rule {r}: {why}")
        failures += not ok
        f = g.A.feats  # auto = the portfolio kNN's pick (SEL2, D-196), selector = the row-split kNN's (clamped)
        a_cfg, s_cfg = tuple(ext().select(*f[:3], f[3], N, False)), g.A.config(N, "selector")
        if not ext().valid(*a_cfg, N, 0):  # no kernel for the pick at this N: auto falls back to the row-split pick
            a_cfg = s_cfg
        ok = g.A.config(N, "auto") == a_cfg and s_cfg[4] == 0 and ext().valid(*s_cfg, N, 0)
        print(f"  {'ok  ' if ok else 'FAIL'} N={N} auto binding {g.A.config(N, 'auto')}, selector {s_cfg}")
        failures += not ok
        for prec, bf in ((1, False), (2, True)):  # lowp auto doubles VEC when that kernel exists (D-197)
            lp = g.A.config(N, "auto", True, bf)
            v0 = clamp_lowp(*a_cfg[:4], N)[2] if a_cfg[4] == 0 else a_cfg[2]  # VEC before doubling
            ok = ext().valid(*lp, N, prec) and lp[2] in (v0, min(2 * v0, 4))
            print(f"  {'ok  ' if ok else 'FAIL'} N={N} lowp auto ({'bf16' if bf else 'f16'}) {lp}")
            failures += not ok
        try:
            spmm(g, X, "merge", reduce="max")
            print(f"  FAIL N={N} merge + max did not raise")
            failures += 1
        except ValueError:
            print(f"  ok   N={N} merge + max raises ValueError")


LOWP = ((torch.float16, 2.0 ** -11), (torch.bfloat16, 2.0 ** -8))


def _csr(c, absolute=False):
    return torch.sparse_csr_tensor(c.rowptr, c.colind, c.val.abs() if absolute else c.val, (c.M, c.K), check_invariants=False)


def within(got, want, bound, what):
    """|got - want| <= 3 u * sum|a b| (bound already holds 3 u * sum|a b|), elementwise."""
    global failures
    err = (got.float() - want).abs()
    ok = bool((err <= bound + 1e-30).all())
    rel = (err / bound.clamp_min(1e-30)).max().item() if err.numel() else 0.0
    print(f"  {'ok  ' if ok else 'FAIL'} {what}: max err / bound {rel:.2f}")
    failures += not ok


def check_lowp(name, A: sp.csr_matrix, Ns, configs):
    g = Graph.from_scipy(A)
    ref, refT, absA, absAT = _csr(g.A), _csr(g.AT), _csr(g.A, True), _csr(g.AT, True)
    print(f"{name} (float16 / bfloat16): {A.shape[0]}x{A.shape[1]}, nnz {A.nnz}")
    for dtype, u in LOWP:
        for N in Ns:
            X = torch.randn(A.shape[1], N, device="cuda").to(dtype).requires_grad_()
            Xf = X.detach().float()
            want = torch.sparse.mm(ref, Xf)
            bound = 3 * u * torch.sparse.mm(absA, Xf.abs())
            dY = torch.randn(A.shape[0], N, device="cuda").to(dtype)
            want_g = torch.sparse.mm(refT, dY.float())
            bound_g = 3 * u * torch.sparse.mm(absAT, dY.float().abs())
            for cfg in configs:
                got = spmm(g, X, cfg)
                (gx,) = torch.autograd.grad(got, X, dY)
                tag = f"{dtype} N={N} {cfg}"
                if got.dtype != dtype or gx.dtype != dtype:
                    print(f"  FAIL {tag}: output dtype {got.dtype}, grad dtype {gx.dtype}")
                    globals()["failures"] += 1
                    continue
                within(got, want, bound, f"{tag} forward")
                within(gx, want_g, bound_g, f"{tag} backward (A^T)")
                if isinstance(cfg, str) and cfg in ("merge", "rulebook", "auto") or (isinstance(cfg, tuple) and len(cfg) == 5):
                    same = torch.equal(got, spmm(g, X, cfg))
                    print(f"  {'ok  ' if same else 'FAIL'} {tag} deterministic")
                    globals()["failures"] += not same
            try:
                spmm(g, X, "paper", reduce="max")
                print(f"  FAIL {dtype} N={N} max did not raise")
                globals()["failures"] += 1
            except ValueError:
                print(f"  ok   {dtype} N={N} max raises ValueError")


def check_hybrid_select():
    """select_topk: rank 1 == select(..., False); k = 9 has no duplicates and starts with the k = 4 list."""
    global failures
    bad = total = 0
    for d in (1.5, 4, 16, 64, 300):
        for cv in (0, 0.5, 2, 8):
            for fl in (0, 0.5, 1):
                for M in (1000, 100000, 4000000):
                    for N in (1, 3, 16, 17, 32, 33, 64, 100, 128, 256, 512):
                        total += 1
                        f = (d, cv, fl, M, N)
                        t1, t4, t9 = (ext().select_topk(*f, k) for k in (1, 4, 9))
                        t9 = [tuple(c) for c in t9]
                        ok = (list(t1[0]) == list(ext().select(d, cv, fl, M, N, False)) and len(t9) >= 1 and len(set(t9)) == len(t9)
                              and [tuple(c) for c in t4] == t9[:4])
                        bad += not ok
    print(f"  {'ok  ' if not bad else 'FAIL'} select_topk over {total} grid points: {bad} bad")
    failures += bool(bad)


def check_hybrid(name, A: sp.csr_matrix, Ns):
    """config="hybrid": every trial call and every later call is correct; the pick is the fastest candidate."""
    global failures
    g = Graph.from_scipy(A)
    ref, refT = g.torch_csr(), _csr(g.AT)
    absA, absAT = _csr(g.A, True), _csr(g.AT, True)
    print(f"{name} (hybrid): {A.shape[0]}x{A.shape[1]}, nnz {A.nnz}")
    k = HYBRID_K
    for dtype in (torch.float32, torch.float16):
        u = 2.0 ** -11
        L = int(np.diff(A.indptr).max()) if A.nnz else 1
        LT = int(np.diff(A.tocsc().indptr).max()) if A.nnz else 1
        # fp32: both sides may sum a row in a different order, each within L * 2^-24 * sum|a b| (summation bound);
        # fp16: output rounding 3 u * sum|a b|, plus 2^-24 for outputs in fp16's subnormal range (absolute spacing)
        tol32, tol32T, sub16 = 2 * L * 2.0 ** -24, 2 * LT * 2.0 ** -24, 2.0 ** -24
        for N in Ns:
            ncall = HYBRID_ROUNDS * k + 3
            tag = f"{dtype} N={N} hybrid"
            for call in range(ncall):
                X = torch.randn(A.shape[1], N, device="cuda").to(dtype).requires_grad_()
                Xf = X.detach().float()
                dY = torch.randn(A.shape[0], N, device="cuda").to(dtype)
                got = spmm(g, X, "hybrid")
                (gx,) = torch.autograd.grad(got, X, dY)
                want, want_g = torch.sparse.mm(ref, Xf), torch.sparse.mm(refT, dY.float())
                if dtype == torch.float32:
                    within(got.detach(), want, tol32 * torch.sparse.mm(absA, Xf.abs()) + 1e-30, f"{tag} call {call} forward")
                    within(gx, want_g, tol32T * torch.sparse.mm(absAT, dY.float().abs()) + 1e-30, f"{tag} call {call} backward")
                else:
                    within(got, want, 3 * u * torch.sparse.mm(absA, Xf.abs()) + sub16, f"{tag} call {call} forward")
                    within(gx, want_g, 3 * u * torch.sparse.mm(absAT, dY.float().abs()) + sub16, f"{tag} call {call} backward")
            for nm, c in (("A", g.A), ("A^T", g.AT)):
                st = c.hybrid_state(N, dtype)
                trials = HYBRID_ROUNDS * len(st["cands"])
                t = st["times_ms"]
                ok = (st["pick"] in st["cands"] and st["calls"] == trials and t is not None
                      and all(x is not None and np.isfinite(x) and x > 0 for x in t) and st["pick"] == st["cands"][t.index(min(t))])
                print(f"  {'ok  ' if ok else 'FAIL'} {tag} {nm} state: {len(st['cands'])} cands, pick {st['pick']}, times {t}")
                failures += not ok
                ok = c.config(N, "hybrid", dtype != torch.float32) == st["pick"]
                print(f"  {'ok  ' if ok else 'FAIL'} {tag} {nm} config() returns the pick")
                failures += not ok
            X = torch.randn(A.shape[1], N, device="cuda")
            same = torch.equal(spmm(g, X, "hybrid", reduce="max"), spmm(g, X, "auto", reduce="max")) if dtype == torch.float32 else True
            print(f"  {'ok  ' if same else 'FAIL'} {tag} reduce=max equals auto")
            failures += not same
            g1 = ("hybrid", 1)
            Xd = torch.randn(A.shape[1], N, device="cuda").to(dtype)
            for _ in range(HYBRID_ROUNDS + 1):
                spmm(g, Xd, g1)
            st = g.A.hybrid_state(N, dtype, 1)
            ok = st["pick"] == g.A.config(N, "auto", dtype != torch.float32) and len(st["cands"]) == 1
            print(f"  {'ok  ' if ok else 'FAIL'} {tag} ('hybrid', 1) pick {st['pick']} == auto {g.A.config(N, 'auto', dtype != torch.float32)}")
            failures += not ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/gespmm-data"))
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    configs = ["selector", "rulebook", "auto", "paper", (1, 1, 4), (4, 16, 1), (8, 2, 2), (2, 4, 1, 8), (1, 2, 2, 16)]  # last two: sub-warp
    configs += ["merge", (1, 2, 1, 32, 32), (2, 4, 2, 32, 128), (1, 1, 4, 32, 64), (1, 2, 2, 16, 32), (2, 2, 1, 8, 32)]  # merge path
    # rectangular, empty rows, one long row
    A = sp.random(300, 500, density=0.02, format="csr", random_state=1, dtype=np.float32)
    A = sp.vstack([A, sp.csr_matrix((5, 500), dtype=np.float32), sp.csr_matrix(rng.random((1, 500)).astype(np.float32))]).tocsr()
    check("random rectangular", A, [1, 7, 16, 33, 64, 100, 256], configs)
    lowp_configs = ["selector", "rulebook", "auto", "paper", "merge", (1, 1, 4), (8, 2, 2), (2, 4, 1, 8), (1, 2, 2, 16),
                    (1, 2, 1, 32, 32), (2, 4, 2, 32, 128), (2, 2, 1, 8, 32)]
    check_lowp("random rectangular", A, [1, 7, 16, 33, 64, 100, 256], lowp_configs)
    cora = os.path.join(a.data, "gnn", "cora.csrbin")
    if os.path.exists(cora):
        check("Cora (GCN-normalised)", gcn_normalize(read_csrbin(cora)), [7, 16, 64, 256], configs)
        check_lowp("Cora (GCN-normalised)", gcn_normalize(read_csrbin(cora)), [7, 16, 64, 256], lowp_configs)
    print("hybrid select_topk:")
    check_hybrid_select()
    lens = rng.integers(0, 40, 3000)
    lens[::7] = 0
    lens[5] = 1500
    R = sp.csr_matrix((rng.random(int(lens.sum())).astype(np.float32), np.concatenate([rng.choice(3000, int(l), replace=False) for l in lens]),
                       np.concatenate([[0], np.cumsum(lens)])), shape=(3000, 3000))
    check_hybrid("random uneven 3000x3000", R, [16, 33, 128])
    if os.path.exists(cora):
        check_hybrid("Cora (GCN-normalised)", gcn_normalize(read_csrbin(cora)), [16, 33, 128])
    print("all passed" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
