# Container (Singularity 3.7)

`container/gespmm.def` builds a toolchain image: CUDA 12.9.2 devel on Ubuntu 22.04 (`nvidia/cuda:12.9.2-devel-ubuntu22.04`,
tag checked on Docker Hub), gcc 12, CMake 3.30 (Kitware binary; 22.04 ships 3.22 and the project needs 3.24),
oneAPI MKL `intel-oneapi-mkl-devel=2026.1.0-236` (checked against Intel's apt index; ARC runs MKL 2026.1, the repository
also lists 2026.0.0-908 and 2026.2.x), and a conda env named `gespmm` created from `environment.yml`
(python 3.11, numpy, pandas, scipy, scikit-learn, torch cu128). The repository is not copied in; run the container
with the checkout as the working directory (Singularity binds `$PWD`) or add `--bind /path/to/repo:/work --pwd /work`.
AOCL-Sparse is not in the image (CMake skips that baseline).

## Build the image (ARC)

    mkdir -p logs && sbatch scripts/slurm/container_build.sbatch     # writes container/gespmm.sif, log in logs/container_build_<jobid>.out

Assumptions, not verified from the Mac: module `singularity/3.7.1` is loadable in a batch job; `--fakeroot` works for
your account (needs user namespaces and an `/etc/subuid` entry; otherwise the build fails with a fakeroot error and the
image has to be built on a machine where you have root, then copied); compute nodes reach Docker Hub, GitHub and
apt.repos.intel.com. `--remote` needs a Sylabs account and is not used. The build needs about 12 GB of cache and temp
space, set under `~/.singularity` by the script.

## Configure, build and test (one line, inside a GPU job)

    singularity exec --nv container/gespmm.sif bash -c 'cmake -S . -B build-sif -DCMAKE_BUILD_TYPE=Release && cmake --build build-sif -j"$(nproc)" && ctest --test-dir build-sif --output-on-failure'

Run it from the repository root in a Slurm job on a GPU node, for example
`srun -p rtx5060ti16g -N 1 -c 8 -t 01:00:00 bash -c 'module load singularity/3.7.1 && singularity exec --nv ...'`.
`--nv` exposes the host driver; without a GPU the `kernels` test skips itself (exit 77) and the CPU tests still run.
`build-sif/` is covered by the `build*/` entry in `.gitignore`. The CPU kernels are compiled with `-march=native`
for the node that builds them; pass `-DGESPMM_CPU_MARCH=znver4` to match ARC.

PyTorch operator inside the container: `singularity exec --nv container/gespmm.sif pip install --no-build-isolation .`
needs a writable site-packages; use `pip install --user` or `PYTHONUSERBASE=$PWD/.pyuser`, or just run `torch_ext/test_op.py`
(builds just-in-time).
