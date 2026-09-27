#!/usr/bin/env bash
#SBATCH -J gespmm-synth
#SBATCH -p normal          # any CPU node; turin nodes are often held for the GPU partitions
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 01:00:00
#SBATCH -o gen_synth_%j.out
# Generates the 39 synthetic matrices (~3 GB) into ~/gespmm-data/synth, then re-indexes all data.
# From the repo root, after building build-arc:  sbatch scripts/slurm/gen_synth.sbatch
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
bash scripts/data/gen_synth_set.sh
