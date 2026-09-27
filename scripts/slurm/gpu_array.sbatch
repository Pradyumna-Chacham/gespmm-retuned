#!/usr/bin/env bash
#SBATCH -J gespmm-gpu
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH -o logs/gpu_%A_%a.out
# One matrix per array task, from ~/gespmm-data/manifest.txt (line = task id + 1).
# Submit from the repo root; %7 caps it at the 7 RTX 5060 Ti nodes:
#   mkdir -p logs
#   sbatch --array=0-$(($(wc -l < ~/gespmm-data/manifest.txt) - 1))%7 scripts/slurm/gpu_array.sbatch
# Optional environment overrides (pass with sbatch --export=ALL,VARIANTS=...,TAG=...):
#   VARIANTS  bench_gpu --variants   (default: legacy,paper,cusparse = the reproduction run)
#   NS        bench_gpu --N          (default: 16,32,64,128,256,512)
#   TAG       results subdirectory   (default: repro)
#   MANIFEST  matrix list            (default: ~/gespmm-data/manifest.txt; must be under $HOME,
#             because /tmp is local to each node)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1

MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifest.txt}"
VARIANTS="${VARIANTS:-legacy,paper,cusparse}"
NS="${NS:-16,32,64,128,256,512}"
TAG="${TAG:-repro}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

MATRIX="$(sed -n "$((TASK + 1))p" "$MANIFEST")"
[ -n "$MATRIX" ] || { echo "no manifest line $((TASK + 1))"; exit 1; }
NAME="$(basename "$MATRIX" .csrbin)"
OUTDIR="results/raw/$TAG"
mkdir -p "$OUTDIR"

echo "task $TASK: $NAME on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-16}"   # the host-side validator is OpenMP
./build-arc/bench_gpu --matrix "$MATRIX" --N "$NS" --variants "$VARIANTS" \
  --device-name "5060" --out "$OUTDIR/gpu_${NAME}.csv"
