# Sourced by G9 jobs (never run on the login node). Home is capped at 40 GB, so the G9 baselines stay small there:
#   g9_dgl_env  : python 3.12 + torch 2.4.0 cu124 + DGL 2.4.0 (dglteam conda build, Ada only) created on the compute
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
  if [ ! -x "$env/bin/ninja" ] || ! "$env/bin/python" -c 'import dgl, torch_geometric' 2>/dev/null; then
    rm -rf "$G9_LOCAL/gespmm-dgl"
    # data.dgl.ai (DGL's pip wheel index) refuses TLS from ARC and from campus (Nov 21), so DGL comes from the
    # dglteam conda channel (anaconda.org), which carries the same 2.4.0 build for torch 2.4 + cu124 (py312).
    # The dgl conda package depends only on networkx / numpy / psutil / requests / scipy / tqdm (no pytorch), which
    # conda-forge supplies; torch then comes from pip so it matches DGL's th24 + cu124 build. ninja: our extension's JIT build.
    conda create -y -q -p "$env" -c dglteam/label/th24_cu124 -c conda-forge --override-channels \
      python=3.12 dgl=2.4.0 'numpy<2' scipy pandas networkx requests tqdm psutil pydantic pyyaml packaging ninja
    "$env/bin/pip" install -q torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
    "$env/bin/pip" install -q torch_geometric   # with its pure-Python deps (xxhash, aiohttp, ...); torch is already there
  fi
  conda activate "$env"
}

g9_pyg_env() {
  g9_local
  source scripts/env_arc.sh >/dev/null 2>&1   # gespmm env + CUDA_HOME = 12.9 (the default nvcc is 13.4, which
                                              # torch's extension builder rejects against torch's cu128)
  conda activate gespmm
  local ov=$HOME/gespmm-ext/pyg
  if [ ! -e "$ov/.complete" ]; then
    rm -rf "$HOME/gespmm-ext/pyg"; mkdir -p "$ov"
    pip install -q --no-deps --target "$ov" torch_geometric
    # torch_geometric's pure-Python deps that `gespmm` lacks (numpy / jinja2 / fsspec / pyparsing come from the env)
    pip install -q --target "$ov" aiohttp psutil requests tqdm xxhash
    # optional fused kernels; failure is recorded, not fatal
    TORCH_CUDA_ARCH_LIST='8.9;12.0' FORCE_CUDA=1 MAX_JOBS=16 \
      pip install --no-deps --no-build-isolation --target "$ov" torch_scatter torch_sparse \
      > "$HOME/gespmm-ext/pyg_ext_build.log" 2>&1 && echo ok > "$ov/.ext_ok" \
      || echo "torch_scatter/torch_sparse build failed (see ~/gespmm-ext/pyg_ext_build.log)"
    touch "$ov/.complete"
  fi
  export PYTHONPATH=$ov${PYTHONPATH:+:$PYTHONPATH}
}
