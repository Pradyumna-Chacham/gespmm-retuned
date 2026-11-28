"""Builds the CUDA extension gespmm_torch (torch_ext/gespmm_torch.cu) at install time.

    pip install --no-build-isolation .            # from the repository root, CUDA toolkit (nvcc) on PATH
    TORCH_CUDA_ARCH_LIST="8.9;12.0" pip install --no-build-isolation .   # only the architectures you need

Default architectures are the ones CMakeLists.txt builds (sm_61 75 86 89 120; sm_120 needs CUDA >= 12.8 and a
torch build for it, e.g. the cu128 wheels).
"""
import os
import sys

from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))
NO_CUDA_MSG = (
    "gespmm: cannot build the CUDA extension: no CUDA toolkit found (nvcc / CUDA_HOME). "
    "Install the CUDA toolkit (12.x; on ARC: source scripts/env_arc.sh) and make sure nvcc is on PATH or "
    "CUDA_HOME is set, then rerun: pip install --no-build-isolation ."
)
NO_TORCH_MSG = (
    "gespmm: building needs PyTorch in this environment (setup.py compiles against it). "
    "Install torch first and use: pip install --no-build-isolation ."
)

try:
    import torch  # noqa: F401
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
except ImportError:
    CUDA_HOME = BuildExtension = CUDAExtension = None
except Exception:  # torch present but its CUDA bits unusable
    CUDA_HOME = BuildExtension = CUDAExtension = None


def _have_nvcc():
    return CUDA_HOME is not None and os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc"))


if CUDAExtension is None or not _have_nvcc():
    # No torch or no CUDA toolkit: metadata and sdist still work, any build step stops with a clear message.
    from setuptools import Extension
    from setuptools.command.build_ext import build_ext as _be

    class _CannotBuild(_be):
        def run(self):
            sys.exit(NO_TORCH_MSG if CUDAExtension is None else NO_CUDA_MSG)

    ext_modules = [Extension("gespmm_torch", ["torch_ext/gespmm_torch.cu"])]
    cmdclass = {"build_ext": _CannotBuild}
else:

    class GespmmBuildExt(BuildExtension):
        def run(self):
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "6.1;7.5;8.6;8.9;12.0")
            super().run()

    ext_modules = [
        CUDAExtension(
            name="gespmm_torch",
            sources=["torch_ext/gespmm_torch.cu"],
            include_dirs=[os.path.join(HERE, "include"), os.path.join(HERE, "gpu")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-Wno-deprecated-gpu-targets"],
            },
        )
    ]
    cmdclass = {"build_ext": GespmmBuildExt}

setup(ext_modules=ext_modules, cmdclass=cmdclass)
