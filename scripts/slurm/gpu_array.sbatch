#!/usr/bin/env bash
#SBATCH -J gespmm-gpu
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 08:00:00
#SBATCH -o logs/gpu_%A_%a.out
# One matrix per array task, from a manifest (line = task id + 1). Submit from the repo root;
# %9 caps it at the partition's 9 RTX 5060 Ti nodes (scripts/run_all.sh does all of this for you):
#   mkdir -p logs
#   sbatch --array=0-$(($(wc -l < ~/gespmm-data/manifest.txt) - 1))%9 scripts/slurm/gpu_array.sbatch
#
# Environment overrides: set them in the shell, then submit with --export=ALL, e.g.
#   EXP=X2 NS=16,128,512 EXTRA="--autotune" sbatch --array=... --export=ALL <this script>
# (never --export=ALL,NS=16,128: sbatch splits --export on commas and keeps only NS=16)
#   EXP         experiment id, also the results subdirectory   (default: X1)
#   VARIANTS    bench_gpu --variants                          (default: legacy,paper,cusparse)
#   NS          bench_gpu --N                                 (default: 16,32,64,128,256,512)
#   EXTRA       more bench_gpu flags, e.g. "--autotune --ldg-ablation"
#   MANIFEST    matrix list; must be under $HOME (/tmp is node-local)   (default: ~/gespmm-data/manifest.txt)
#   DEVICE_NAME expected GPU name substring                      (default: 5060)
#   BEST_DIR    if set, append the variants in $BEST_DIR/<matrix>.txt (the per-matrix best configs
#               written by scripts/analysis/best_configs.py after X2)
#   BUILD       build directory holding bench_gpu                (default: build-arc)
#   GESPMM_RUN_ID  campaign id stamped into every row (the orchestrator sets it)
# Re-submitting the same array is safe: finished matrices (<csv>.done) are skipped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
source scripts/slurm/gpu_check.sh

MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifest.txt}"
EXP="${EXP:-X1}"
VARIANTS="${VARIANTS:-legacy,paper,cusparse}"
NS="${NS:-16,32,64,128,256,512}"
EXTRA="${EXTRA:-}"
DEVICE_NAME="${DEVICE_NAME:-5060}"
BUILD="${BUILD:-build-arc}"
BEST_DIR="${BEST_DIR:-}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

MATRIX="$(sed -n "$((TASK + 1))p" "$MANIFEST")"
[ -n "$MATRIX" ] || { echo "no manifest line $((TASK + 1))"; exit 1; }
NAME="$(basename "$MATRIX" .csrbin)"
if [ -n "$BEST_DIR" ]; then
  # best_configs.py writes a (possibly empty) file for every matrix it saw in X2; no file means X2
  # hasn't finished this matrix, so fail and let resubmit_failed.sh retry after the next best step.
  [ -e "$BEST_DIR/$NAME.txt" ] || { echo "no $BEST_DIR/$NAME.txt yet"; exit 1; }
  [ -s "$BEST_DIR/$NAME.txt" ] && VARIANTS="$VARIANTS,$(paste -sd, "$BEST_DIR/$NAME.txt")"
fi
OUTDIR="results/raw/$EXP"
mkdir -p "$OUTDIR"

echo "task $TASK: $EXP $NAME on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader); variants: $VARIANTS"
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-16}"   # the host-side validator is OpenMP
# shellcheck disable=SC2086  # EXTRA is intentionally word-split into flags
"./$BUILD/bench_gpu" --matrix "$MATRIX" --N "$NS" --variants "$VARIANTS" --exp "$EXP" \
  --device-name "$DEVICE_NAME" --skip-existing $EXTRA --out "$OUTDIR/gpu_${NAME}.csv"
