#!/usr/bin/env bash
# GPU part, P0, G9 (docs/review/GPU.md): end-to-end 2-layer GCN with DGL and PyG aggregation baselines next to ours
# and torch.sparse, as three Slurm jobs (one per GPU type; DGL needs the Ada-only env, PyG the `gespmm` env).
# Needs the envs from gpu_p0_g9_envs.sh (they are also built on demand by g9_env_lib.sh).
#   bash scripts/sprint/gpu_p0_g9_run.sh        (ARC login node, after scripts/sync_arc.sh; submits only)
# Outputs: results/raw/G9/torch_gcn_{4060ti,5060ti,rtx6000}.csv ; logs: logs/g9run_<tag>_<jobid>.out
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs results/raw/G9

GRAPHS=cora,citeseer,pubmed,grid_d16_cov1,amazon0601,web-Google,roadNet-CA,wiki-Talk,cit-Patents,soc-LiveJournal1
RUN='python torch_ext/bench_gcn.py --exp G9 --hidden 16,64,256 --graphs'

# 4060 Ti: DGL env (no torch_sparse there). nvcc is for our JIT-compiled extension only.
a=$(sbatch --parsable -J gespmm-g9run-4060ti -p rtx4060ti16g -N 1 --exclusive -t 02:00:00 -o logs/g9run_4060ti_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_dgl_env
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9
export PATH=\$CUDA_HOME/bin:\$PATH
$RUN $GRAPHS --out results/raw/G9/torch_gcn_4060ti.csv --backends torch_sparse,ours_auto,ours_paper,dgl,pyg_scatter")

# 5060 Ti and RTX 6000: gespmm env + PyG overlay (g9_pyg_env sources env_arc.sh itself).
b=$(sbatch --parsable -J gespmm-g9run-5060ti -p rtx5060ti16g -N 1 --exclusive -t 02:00:00 -o logs/g9run_5060ti_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_pyg_env
$RUN $GRAPHS --out results/raw/G9/torch_gcn_5060ti.csv --backends torch_sparse,ours_auto,ours_paper,pyg_sparse,pyg_scatter")

c=$(sbatch --parsable -J gespmm-g9run-rtx6000 -p rtx6000 -N 1 --exclusive -t 02:00:00 -o logs/g9run_rtx6000_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_pyg_env
$RUN $GRAPHS --out results/raw/G9/torch_gcn_rtx6000.csv --backends torch_sparse,ours_auto,ours_paper,pyg_sparse,pyg_scatter")

echo "g9 run: 4060ti ${a%%;*}  5060ti ${b%%;*}  rtx6000 ${c%%;*}"
