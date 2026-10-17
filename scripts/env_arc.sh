# Source this on ARC (login or compute node, interactive or batch):  source scripts/env_arc.sh
# nvhpc/25.5 = CUDA 12.9, the only installed toolkit covering sm_61..sm_120.
# Do NOT switch to nvhpc/25.9+ (CUDA 13 drops Pascal) or 24.x/25.1 (CUDA 12.6, no sm_120).
# The cmake/4.3.4 module is broken (missing libjsoncpp.so.19); system /usr/bin/cmake is 3.26.5, which is enough.
# Batch jobs started from a non-login shell may not have the `module` function: initialise Lmod.
if ! type module >/dev/null 2>&1 && [ -f /etc/profile.d/lmod.sh ]; then source /etc/profile.d/lmod.sh; fi
module unload cmake 2>/dev/null
module load nvhpc/25.5 2>/dev/null || echo "env_arc: module load nvhpc/25.5 failed; using explicit paths" >&2

export NVHPC_ROOT=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5
export CUDA_HOME=$NVHPC_ROOT/cuda/12.9
export PATH=$CUDA_HOME/bin:$NVHPC_ROOT/profilers/Nsight_Compute:$NVHPC_ROOT/profilers/Nsight_Systems/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$NVHPC_ROOT/math_libs/12.9/lib64:$LD_LIBRARY_PATH
# cuSPARSE's headers and libraries live in math_libs, which only the module put on the search paths;
# set them explicitly so a compute-node build works with or without the module (D-144).
export CPATH=$NVHPC_ROOT/math_libs/12.9/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$NVHPC_ROOT/math_libs/12.9/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}

# nvhpc puts nvc/nvc++ on PATH; keep host compilation on gcc 12.
export CC=gcc CXX=g++ CUDAHOSTCXX=g++

export GESPMM_DATA=$HOME/gespmm-data

if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate gespmm 2>/dev/null || echo "env_arc: conda env 'gespmm' not created yet (run scripts/arc/setup_miniforge.sh)"
fi

# MKL (CPU baseline): use GNU OpenMP like our own kernels, pin threads to cores.
export MKL_THREADING_LAYER=GNU
export OMP_PROC_BIND=close OMP_PLACES=cores
