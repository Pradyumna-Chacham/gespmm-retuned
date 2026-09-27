#!/usr/bin/env bash
#SBATCH -J gespmm-fetch
#SBATCH -p normal          # any CPU node; turin nodes are often held for the GPU partitions
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 06:00:00
#SBATCH -o fetch_data_%j.out
# Downloads + converts all real datasets on a CPU node (compute nodes have internet).
# Build first (login node is fine):  cmake -S . -B build-arc && cmake --build build-arc -j
# Then from the repo root:           sbatch scripts/slurm/fetch_data.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh
export OMP_NUM_THREADS=2   # mtx2csr's per-row sort; 4 conversions x 2 threads = 8 cores
JOBS=4 bash scripts/data/fetch_datasets.sh
