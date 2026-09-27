#!/usr/bin/env bash
# One-time: install Miniforge into $HOME/miniforge3 and create the 'gespmm' env.
# Run on the ARC login node (needs internet), inside tmux so it survives disconnects:
#   tmux new -s install ; bash scripts/arc/setup_miniforge.sh
set -euo pipefail
# pip would otherwise keep a second ~3 GB copy of the torch/CUDA wheels in ~/.cache/pip (40 GB quota).
export PIP_NO_CACHE_DIR=1
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PREFIX="$HOME/miniforge3"

if [ ! -x "$PREFIX/bin/conda" ]; then
  installer="$(mktemp -d)/Miniforge3.sh"
  curl -fsSL -o "$installer" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$installer" -b -p "$PREFIX"
  rm -f "$installer"
fi

source "$PREFIX/etc/profile.d/conda.sh"
if conda env list | grep -qE '^gespmm\s'; then
  conda env update -n gespmm -f "$REPO_DIR/environment.yml" --prune
else
  conda env create -f "$REPO_DIR/environment.yml"
fi
conda clean -afy >/dev/null   # drop the package cache; env files are hardlinks and stay

# ARC's default gnu12 module puts gcc 12's libstdc++ on LD_LIBRARY_PATH, which is older than the
# one conda's scipy/torch need (CXXABI_1.3.15). While the env is active, put ONLY conda's C++
# runtime first. It is backward compatible, so our gcc-12-built tools keep working.
ENV_DIR="$PREFIX/envs/gespmm"
mkdir -p "$ENV_DIR/lib/stdcxx-first" "$ENV_DIR/etc/conda/activate.d" "$ENV_DIR/etc/conda/deactivate.d"
ln -sf ../libstdc++.so.6 "$ENV_DIR/lib/stdcxx-first/libstdc++.so.6"
ln -sf ../libgcc_s.so.1 "$ENV_DIR/lib/stdcxx-first/libgcc_s.so.1"
cat > "$ENV_DIR/etc/conda/activate.d/stdcxx-first.sh" <<'EOS'
export GESPMM_SAVED_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/stdcxx-first${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOS
cat > "$ENV_DIR/etc/conda/deactivate.d/stdcxx-first.sh" <<'EOS'
export LD_LIBRARY_PATH="$GESPMM_SAVED_LD_LIBRARY_PATH"
unset GESPMM_SAVED_LD_LIBRARY_PATH
EOS
du -sh "$PREFIX" "$HOME/.cache/pip" 2>/dev/null || true

conda activate gespmm
python - <<'EOF'
import torch, numpy, sklearn, pandas
print("python ok: torch", torch.__version__, "cuda", torch.version.cuda,
      "archs", torch.cuda.get_arch_list() if torch.cuda.is_available() else "(no GPU on this node)")
EOF
