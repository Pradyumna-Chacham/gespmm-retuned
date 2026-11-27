"""PyTorch front end for our GE-SpMM kernel.

    from gespmm_op import Graph, spmm
    g = Graph.from_scipy(A_csr)          # once per graph: device CSR, its transpose, features
    Y = spmm(g, X)                       # A @ X, differentiable w.r.t. X (backward uses A^T)
    Y = spmm(g, X, config="paper")       # the paper's CF 2 / RPB 8 / VEC 1
    Y = spmm(g, X, config=(1, 4, 1))     # an explicit (cf, rpb, vec[, sub])
    Y = spmm(g, X, config="merge")       # merge path (deterministic, sum only): merge_config(N)
    Y = spmm(g, X, config=(1, 2, 2, 8, 64))  # (cf, rpb, vec, sub, items): items 0 = row split, >= 1 = merge
                                         # path with that many rows + nonzeros per segment

Merge path keeps one plan per matrix (and per transpose) and items value, built lazily on first use and
rebuilt when N outgrows it; do not use one Graph on two streams at once. reduce="max" needs row split.

    Y = spmm(g, X, config="rulebook")    # the rulebook (include/rulebook_generated.hpp): merge path when R1 says
                                         # so, else its row split; reduce="max" uses the row split
    Y = spmm(g, X, config="selector")    # the row-split-only version of the kNN selector (include/selector_generated.hpp)

The default config is "auto": one kNN over a portfolio of configs that may include merge-path members
(include/selector_generated.hpp, trained on sweep Z2); reduce="max" uses the row-split-only selector.
B may be float32, float16 or bfloat16 (sum only): the output has B's dtype, A's values and every sum stay fp32.
A lowp row split runs at SUB 32 / CF <= 4 (clamp_lowp); a lowp merge plan is built with lowp=True and cached apart;
under fp16 / bf16 "auto" doubles the chosen VEC (capped at 4) when that kernel exists (D-197).
The extension is built just-in-time on first use (cached under ~/.cache/torch_extensions).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_ext = None
PAPER = (2, 8, 1)


def merge_config(n: int) -> tuple[int, int, int, int, int]:
    """(cf, rpb, vec, sub, items) of config="merge" at width n (D-171, from job 329227: within a median 1-2%
    of the best items-32 merge config at N = 16, 32, 128 and 512). One segment size, D-168's 32, so each
    matrix needs one plan."""
    return (2, 2, 1, 8 if n <= 16 else 16 if n <= 32 else 32, 32)


def ext():
    """Load (building if needed) the CUDA extension, for the current GPU's architecture only."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        import hashlib
        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        # torch's JIT cache keys on the .cu source and flags only, not on included headers: fold a
        # hash of the headers into the flags so a retrained selector or kernel change rebuilds.
        # GESPMM_SELECTOR_DIR (as in CMake) puts another selector_generated.hpp (and rulebook_generated.hpp) ahead of include/.
        sel_dir = os.environ.get("GESPMM_SELECTOR_DIR", "")
        incs = ([sel_dir] if sel_dir else []) + [os.path.join(_REPO, "include"), os.path.join(_REPO, "gpu")]
        h = hashlib.sha1()
        sel = os.path.join(sel_dir, "selector_generated.hpp") if sel_dir else os.path.join(_REPO, "include/selector_generated.hpp")
        rul = os.path.join(sel_dir, "rulebook_generated.hpp") if sel_dir else ""
        if not os.path.exists(rul):  # (the override may hold only the selector)
            rul = os.path.join(_REPO, "include/rulebook_generated.hpp")
        for path in (sel, rul, *(os.path.join(_REPO, r) for r in ("include/features.hpp",
                                                                   "include/csr.hpp", "gpu/gespmm.cuh", "gpu/merge_spmm.cuh",
                                                                   "include/merge_path.hpp"))):
            with open(path, "rb") as f:
                h.update(f.read())
        stamp = f"-DGESPMM_HEADERS_SHA1={h.hexdigest()[:16]}"
        _ext = load(name="gespmm_torch", sources=[os.path.join(_HERE, "gespmm_torch.cu")],
                    extra_include_paths=incs,
                    extra_cuda_cflags=["-O3", "-std=c++17", "-Wno-deprecated-gpu-targets", stamp],
                    extra_cflags=["-O3", "-std=c++17"], verbose=False)
    return _ext


def clamp(cf: int, rpb: int, vec: int, sub: int, n: int) -> tuple[int, int, int, int]:
    """Same rule as include/selector_generated.hpp::clamp_config."""
    if n > 32:
        sub = 32
    if sub != 32:
        cf, vec = min(cf, 2), min(vec, 2)
    while sub * cf * vec > n and (cf > 1 or vec > 1):
        if vec > 1:
            vec //= 2
        else:
            cf //= 2
    if n % vec:
        vec = 1
    return cf, rpb, vec, sub


def clamp_lowp(cf: int, rpb: int, vec: int, sub: int, n: int) -> tuple[int, int, int, int]:
    """Row split in fp16 / bf16 only has SUB 32 and CF <= 4 kernels (as in the bench): a choice with SUB 16 / 8 or
    CF 8 runs with SUB 32 / CF 4."""
    return clamp(min(cf, 4), rpb, vec, 32, n)


@dataclass
class _Csr:
    rowptr: torch.Tensor
    colind: torch.Tensor
    val: torch.Tensor
    M: int
    K: int
    feats: tuple  # (mean_deg, cov, frac_lt32, M, K) for the selector and the rulebook
    _plans: dict = field(default_factory=dict, repr=False)  # (requested items, lowp) -> MergePlan

    @staticmethod
    def build(rowptr: np.ndarray, colind: np.ndarray, val: np.ndarray, K: int, device) -> "_Csr":
        M = len(rowptr) - 1
        lens = np.diff(rowptr).astype(np.float64)
        mean = lens.mean() if M else 0.0
        cov = float(lens.std() / mean) if mean > 0 else 0.0
        feats = (float(mean), cov, float((lens < 32).mean()) if M else 0.0, M, K)
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
        return _Csr(t(rowptr, torch.int32), t(colind, torch.int32), t(val, torch.float32), M, K, feats)

    def config(self, n: int, config, lowp: bool = False, bf16: bool = False) -> tuple[int, int, int, int, int]:
        """(cf, rpb, vec, sub, items) for width n; items 0 = row split, >= 1 = merge path. lowp (fp16 / bf16 B):
        a row split is clamped to SUB 32 / CF <= 4; merge parameters are unchanged; "auto" doubles VEC (capped at 4)
        when that kernel exists (D-197), so a lane moves as many bytes as in fp32."""
        cfg = self._config(n, config)
        if lowp and cfg[4] == 0:
            cfg = (*clamp_lowp(*cfg[:4], n), 0)
        if lowp and config == "auto":
            w = (cfg[0], cfg[1], min(2 * cfg[2], 4), cfg[3], cfg[4])
            if ext().valid(*w, n, 2 if bf16 else 1):
                cfg = w
        return cfg

    def _config(self, n: int, config) -> tuple[int, int, int, int, int]:
        if config == "selector":
            return (*ext().select(*self.feats[:3], self.feats[3], n, True)[:4], 0)
        if config == "rulebook":
            r = self.rule(n)
            return (*r[6:10], r[1]) if r[0] == 2 else (*r[2:6], 0)
        if config == "auto":  # one kNN over a portfolio that may hold merge-path members (items > 0)
            cfg = tuple(ext().select(*self.feats[:3], self.feats[3], n, False))
            if not ext().valid(*cfg, n, 0):  # e.g. a VEC 4 merge member at N = 33: the row-split pick, as bench_gpu does
                return self._config(n, "selector")
            return cfg
        if config == "paper":
            return (*clamp(*PAPER, 32, n), 0)
        cfg = merge_config(n) if config == "merge" else tuple(config)
        if len(cfg) == 5:
            return (*clamp(*cfg[:4], n), int(cfg[4]))
        return (*(clamp(*cfg, n) if len(cfg) == 4 else clamp(*cfg, 32, n)), 0)  # (cf, rpb, vec[, sub])

    def rule(self, n: int) -> list:
        """The rulebook's choice for width n: [decomp, items, row cf, rpb, vec, sub, merge cf, rpb, vec, sub]."""
        mean, cov, _, M, K = self.feats
        return ext().rule(mean, cov, M, K, n)

    def explain_rule(self, n: int) -> str:
        mean, cov, _, M, K = self.feats
        return ext().explain_rule(mean, cov, M, K, n)

    def _plan(self, items: int, n: int, lowp: bool = False):
        """The merge plan for this matrix, `items` and precision class (fp32 or lowp), built on first use and
        rebuilt wider when n > its max_n."""
        key = (items, lowp)
        plan = self._plans.get(key)
        if plan is None or plan.max_n < n:
            max_n = max(plan.max_n if plan is not None else 0, 1 << (n - 1).bit_length())
            self._plans.pop(key, None)  # free the narrower plan before allocating the wider one
            plan = None
            plan = self._plans[key] = ext().merge_plan(self.rowptr, int(self.colind.numel()), items, max_n, lowp)
        return plan

    def mm(self, B: torch.Tensor, config, reduce: str = "sum") -> torch.Tensor:
        lowp = B.dtype in (torch.float16, torch.bfloat16)
        if lowp and reduce == "max":
            raise ValueError("reduce='max' supports float32 only")
        if reduce == "max" and config == "rulebook":  # merge path has no max kernel: use the rulebook's row split
            r = self.rule(B.shape[1])
            cf, rpb, vec, sub, items = *r[2:6], 0
        elif reduce == "max" and config == "auto":  # merge path has no max kernel: use the selector's row split
            cf, rpb, vec, sub, items = self.config(B.shape[1], "selector")
        else:
            cf, rpb, vec, sub, items = self.config(B.shape[1], config, lowp, B.dtype == torch.bfloat16)
        if items > 0:
            if reduce == "max":
                raise ValueError("merge path supports reduce='sum' only")
            return ext().spmm_merge(self.rowptr, self.colind, self.val, B.contiguous(), self._plan(items, B.shape[1], lowp),
                                    cf, rpb, vec, sub)
        if reduce == "max":  # max kernels: full warps, CF <= 4 (gespmm.cuh, pick_crc_max)
            cf, sub = min(cf, 4), 32
        return ext().spmm(self.rowptr, self.colind, self.val, B.contiguous(), cf, rpb, vec, sub, reduce == "max")


class Graph:
    """A sparse matrix on the GPU together with its transpose (for the backward pass)."""

    def __init__(self, a: _Csr, at: _Csr):
        self.A, self.AT = a, at

    @staticmethod
    def from_scipy(m, device="cuda") -> "Graph":
        import scipy.sparse as sp
        m = sp.csr_matrix(m, dtype=np.float32)
        m.sort_indices()
        t = m.T.tocsr()
        t.sort_indices()
        return Graph(_Csr.build(m.indptr, m.indices, m.data, m.shape[1], device),
                     _Csr.build(t.indptr, t.indices, t.data, t.shape[1], device))

    def torch_csr(self) -> torch.Tensor:
        """The same matrix as a torch sparse CSR tensor (for torch.sparse.mm baselines)."""
        return torch.sparse_csr_tensor(self.A.rowptr, self.A.colind, self.A.val, (self.A.M, self.A.K),
                                       check_invariants=False)  # built from a validated CSR


class _SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, graph, config):
        ctx.graph, ctx.config = graph, config
        return graph.A.mm(X, config)

    @staticmethod
    def backward(ctx, dY):
        return ctx.graph.AT.mm(dY.contiguous(), ctx.config), None, None  # dX = A^T dY


class _SpMMMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, graph, config):
        X = X.contiguous()
        Y = graph.A.mm(X, config, "max")
        ctx.graph = graph
        ctx.save_for_backward(X, Y)
        return Y

    @staticmethod
    def backward(ctx, dY):
        X, Y = ctx.saved_tensors
        A = ctx.graph.A  # dX[k, j] = a_ik dY[i, j] for the edge (i, k) that holds row i's maximum in column j
        return ext().spmm_max_backward(A.rowptr, A.colind, A.val, X, Y, dY.contiguous()), None, None


def spmm(graph: Graph, X: torch.Tensor, config="auto", reduce: str = "sum") -> torch.Tensor:
    """reduce = "sum" or "max": out[i, j] = max over row i's nonzeros of a_ik * X[k, j], 0 for an empty
    row (GraphSAGE-style max pooling). Both are differentiable w.r.t. X. For max, the gradient of each
    output goes to the one edge that produced it (the first, if several tie), as in PyG's scatter_max;
    PyTorch's scatter_reduce(amax) instead splits it evenly among ties."""
    if reduce == "max":
        return _SpMMMax.apply(X, graph, config)
    if reduce != "sum":
        raise ValueError(f"reduce must be 'sum' or 'max', not {reduce!r}")
    return _SpMM.apply(X, graph, config)
