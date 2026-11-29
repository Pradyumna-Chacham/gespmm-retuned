"""Installed front end of the GE-SpMM PyTorch operator (pip install .).

    from gespmm import Graph, spmm

Same API as torch_ext/gespmm_op.py (documented there), but the CUDA extension was compiled at install time
(module gespmm_torch) instead of just-in-time, so no nvcc is needed at run time.
"""
import gespmm_op as _op

try:
    import gespmm_torch as _compiled
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "the compiled gespmm_torch extension is missing: this install was built without it. "
        "Reinstall from the repository root with a CUDA toolkit on PATH (pip install --no-build-isolation .)"
    ) from e

_op._ext = _compiled  # gespmm_op.ext() returns this module instead of building one just-in-time

Graph = _op.Graph
spmm = _op.spmm
merge_config = _op.merge_config
clamp = _op.clamp
clamp_lowp = _op.clamp_lowp
ext = _op.ext
HYBRID_K = _op.HYBRID_K
__all__ = ["Graph", "spmm", "merge_config", "clamp", "clamp_lowp", "ext", "HYBRID_K"]
