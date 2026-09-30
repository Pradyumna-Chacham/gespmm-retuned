#!/usr/bin/env bash
#SBATCH -J gespmm-torch
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o logs/torch_%j.out
# X11: PyTorch op correctness test, then the GCN and max-aggregation benchmarks. Builds the extension on first use
# (cached in ~/.cache/torch_extensions). Uses whatever include/selector_generated.hpp is in the
# tree, so run it after the final selector (train_selector.py --model all).
#   EXP=X11 sbatch --export=ALL scripts/slurm/torch_gcn.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
EXP="${EXP:-X11}"
GRAPHS="${GRAPHS:-cora,citeseer,pubmed,grid_d16_cov1}"
mkdir -p "results/raw/$EXP"
echo "== $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) torch $(python -c 'import torch;print(torch.__version__)')"
python torch_ext/test_op.py || { echo "op correctness FAILED, not benchmarking"; exit 1; }
python torch_ext/bench_gcn.py --graphs "$GRAPHS" --exp "$EXP" --out "results/raw/$EXP/torch_gcn.csv"
# max aggregation (I-16) vs PyTorch's gather + scatter_reduce(amax)
python torch_ext/bench_max.py --graphs "${MAX_GRAPHS:-cora,citeseer,pubmed,web-Google,roadNet-CA,com-Amazon}" \
  --exp "$EXP" --out "results/raw/$EXP/maxagg.csv"
