# gespmm: PyTorch operator

GE-SpMM (retuned) as a differentiable `torch` sparse-dense matmul with a learned config selector.
Features may be float32, float16 or bfloat16 (sum only); `reduce="max"` is float32 row split.

## Install

Needs a CUDA toolkit (nvcc, 12.x) and PyTorch with CUDA in the environment. From the repository root:

    pip install --no-build-isolation .

`TORCH_CUDA_ARCH_LIST="8.9;12.0"` limits the architectures (default 6.1 7.5 8.6 8.9 12.0, as in CMake).
Without nvcc the build stops with: "gespmm: cannot build the CUDA extension: no CUDA toolkit found".
Without installing, `torch_ext/gespmm_op.py` still builds the same extension just-in-time on first use.
Test on a GPU node: `python torch_ext/test_op.py`.

## Usage

```python
import scipy.sparse as sp, torch
from gespmm import Graph, spmm            # (or: from gespmm_op import ... when running from torch_ext/)

A = sp.random(10000, 10000, density=1e-3, format="csr", dtype="float32")
g = Graph.from_scipy(A)                   # once per graph: device CSR + its transpose + selector features
X = torch.randn(10000, 128, device="cuda", requires_grad=True)

Y = spmm(g, X)                            # A @ X; config="auto" (learned selector) is the default
Y.sum().backward()                        # dX = A^T @ dY, same kernels

Y16 = spmm(g, X.detach().half())          # fp16 / bf16 features, fp32 accumulation, output in B's dtype
Ymax = spmm(g, X.detach(), reduce="max")  # max aggregation (float32)
Yh = spmm(g, X.detach(), config="hybrid") # opt-in: times the selector's top 4 configs on the first calls, keeps the fastest
Yp = spmm(g, X.detach(), config="paper")  # the paper's fixed config; also "merge", "rulebook", (cf, rpb, vec)
```
