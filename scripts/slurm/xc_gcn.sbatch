#!/usr/bin/env bash
#SBATCH -J gespmm-XC
#SBATCH -p turin
#SBATCH -x c[4-10,27,29,50-53,58-59]
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o logs/xc_%x_%j.out
# XC (D-221, test C): CPU bf16 GCN training against fp32 (docs/review/EXPLAINER_TESTS.md). CPU only, no build needed.
#   mkdir -p logs && sbatch --parsable scripts/slurm/xc_gcn.sbatch      (from the main repo on ARC, after scripts/sync_arc.sh)
# Four modes (f32, f32_coo, cpu_bf16, gpu_style_bf16), graphs and hidden sizes of O5g (cora, citeseer, pubmed, amazon0601;
# hidden 64, 256), seeds 0, 1, 2, 200 epochs, 16 threads. Data under $HOME/gespmm-data (gnn/ and snap/, as bench_gcn.py).
# Result: results/raw/XC/loss.csv (graph,hidden,mode,seed,epoch,loss), rewritten after every graph.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export OMP_PROC_BIND=close OMP_PLACES=cores
mkdir -p results/raw/XC
echo "$(date -Is) $(hostname) $(lscpu | sed -n 's/^Model name: *//p') torch $(python -c 'import torch; print(torch.__version__)')"
lscpu | grep -o -w -E "avx512f|avx512_bf16|amx_bf16" | sort -u | tr "\n" " "; echo
python -W ignore torch_ext/cpu_bf16_gcn.py --data "$HOME/gespmm-data" --graphs cora,citeseer,pubmed,amazon0601 \
  --hidden 64,256 --seeds 0,1,2 --epochs 200 --out results/raw/XC/loss.csv || { echo "cpu_bf16_gcn.py failed"; exit 1; }
touch results/raw/XC/DONE
echo "$(date -Is) done"
