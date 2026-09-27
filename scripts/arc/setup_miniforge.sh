#!/usr/bin/env bash
# One-time: install Miniforge into $HOME/miniforge3 and create the 'gespmm' env.
# Run on the ARC login node (needs internet):  bash scripts/arc/setup_miniforge.sh
set -euo pipefail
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
conda clean -afy >/dev/null   # 40 GB home quota

conda activate gespmm
python - <<'EOF'
import torch, numpy, sklearn, pandas
print("python ok: torch", torch.__version__, "cuda", torch.version.cuda,
      "archs", torch.cuda.get_arch_list() if torch.cuda.is_available() else "(no GPU on this node)")
EOF
