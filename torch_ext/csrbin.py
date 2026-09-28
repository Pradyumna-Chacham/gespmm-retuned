"""Read the project's .csrbin format (include/csr.hpp) into SciPy CSR."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def read_csrbin(path: str) -> sp.csr_matrix:
    with open(path, "rb") as f:
        if f.read(4) != b"CSR1":
            raise ValueError(f"{path}: not a .csrbin file")
        M, K, nnz = np.frombuffer(f.read(24), dtype="<i8")
        rowptr = np.frombuffer(f.read(4 * (M + 1)), dtype="<i4")
        colind = np.frombuffer(f.read(4 * nnz), dtype="<i4")
        val = np.frombuffer(f.read(4 * nnz), dtype="<f4")
    return sp.csr_matrix((val, colind, rowptr), shape=(int(M), int(K)))


def gcn_normalize(a: sp.csr_matrix) -> sp.csr_matrix:
    """Kipf & Welling: A_hat = D^-1/2 (A + I) D^-1/2 on the structure of `a` (values ignored,
    symmetrised so the GCN aggregation is undirected)."""
    s = (a != 0).astype(np.float32)
    s = ((s + s.T) > 0).astype(np.float32)
    s = s + sp.eye(a.shape[0], dtype=np.float32, format="csr")
    s.data[:] = 1.0  # self-loops that already existed count once
    d = np.asarray(s.sum(axis=1)).ravel()
    dinv = sp.diags(1.0 / np.sqrt(d)).astype(np.float32)
    out = (dinv @ s @ dinv).tocsr()
    out.sort_indices()
    return out
