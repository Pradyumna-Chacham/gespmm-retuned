# Sourced by G9 jobs (never run on the login node). Home is capped at 40 GB, so the G9 baselines stay small there:
#   g9_dgl_env  : python 3.11 + torch 2.4.0 cu124 + DGL 2.4.0 (official wheels, Ada only) created on the compute
#                 node's local disk (/tmp/$USER/gespmm-dgl, about 5 GB); built once per node, reused afterwards.
#   g9_pyg_env  : the existing `gespmm` env (torch 2.11 + cu128, runs on Blackwell) plus a PYTHONPATH overlay in
#                 ~/gespmm-ext/pyg holding torch_geometric and, if their source build succeeds, torch_scatter /
#                 torch_sparse compiled for sm_89 + sm_120. Without them PyG falls back to native torch ops.
# Both set PIP_NO_CACHE_DIR and point conda's package cache at local disk so nothing large lands in $HOME.

g9_local() {
  export G9_LOCAL=/tmp/$USER; mkdir -p "$G9_LOCAL"
  export PIP_NO_CACHE_DIR=1 CONDA_PKGS_DIRS=$G9_LOCAL/conda-pkgs TMPDIR=$G9_LOCAL/tmp; mkdir -p "$TMPDIR"
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  echo "local disk: $(df -h /tmp | awk 'NR==2 {print $4}') free on $(hostname)"
}

g9_dgl_env() {
  g9_local
  local env=$G9_LOCAL/gespmm-dgl
  if [ ! -x "$env/bin/python" ] || ! "$env/bin/python" -c 'import dgl' 2>/dev/null; then
    rm -rf "$G9_LOCAL/gespmm-dgl"
    conda create -y -q -p "$env" python=3.11 numpy scipy pandas
    "$env/bin/pip" install -q torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
    "$env/bin/pip" install -q dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
    "$env/bin/pip" install -q torch_geometric
  fi
  conda activate "$env"
}

g9_pyg_env() {
  g9_local
  conda activate gespmm
  local ov=$HOME/gespmm-ext/pyg
  if [ ! -d "$ov/torch_geometric" ]; then
    mkdir -p "$ov"
    pip install -q --no-deps --target "$ov" torch_geometric
    # optional fused kernels; failure is recorded, not fatal
    TORCH_CUDA_ARCH_LIST='8.9;12.0' FORCE_CUDA=1 MAX_JOBS=16 \
      pip install --no-deps --no-build-isolation --target "$ov" torch_scatter torch_sparse \
      > "$ov/../pyg_ext_build.log" 2>&1 && echo ok > "$ov/.ext_ok" || echo "torch_scatter/torch_sparse build failed (see ~/gespmm-ext/pyg_ext_build.log)"
  fi
  export PYTHONPATH=$ov${PYTHONPATH:+:$PYTHONPATH}
}
