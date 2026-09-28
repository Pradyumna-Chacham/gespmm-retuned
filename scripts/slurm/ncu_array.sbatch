#!/usr/bin/env bash
#SBATCH -J gespmm-ncu
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 08:00:00
#SBATCH -o logs/ncu_%A_%a.out
# X6: Nsight Compute counters, one matrix per array task (manifest_profile.txt, 18 matrices):
#   bash scripts/profile/make_manifest.sh
#   sbatch --array=0-17%3 scripts/slurm/ncu_array.sbatch
# Each variant is validated, then exactly one launch is profiled (NVTX range "variant@N").
# Output per matrix: results/raw/$EXP/ncu_<matrix>.ncu-rep (open in Nsight Compute) and
# ncu_<matrix>.csv (raw page, one row per kernel; the kernel name starts with "variant@N/").
#
# Environment overrides: set them in the shell, then submit with --export=ALL, e.g.
#   EXP=X6 NS=128,512 sbatch --array=0-17%3 --export=ALL scripts/slurm/ncu_array.sbatch
# (never --export=ALL,NS=128,512: sbatch splits --export on commas)
#   EXP        results subdirectory (default X6)
#   VARIANTS   default: legacy,paper,cusparse; plus the per-matrix best configs from
#              $BEST_DIR/<matrix>.txt when present (default results/best_configs; written by
#              scripts/analysis/best_configs.py after X2)
#   NS         default: 16,128,512
#   MODE       counters (default): metrics.txt, caches flushed between replay passes
#              warm: same metrics, --cache-control none (L2 keeps data from the validation launch)
#              full: --set full (all sections, source counters) for SASS-level comparisons
#   MANIFEST   default: ~/gespmm-data/manifest_profile.txt
# ncu locks clocks to base by default, so ncu durations are not comparable to bench timings;
# use ncu for counters only.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
source scripts/slurm/gpu_check.sh

MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifest_profile.txt}"
EXP="${EXP:-X6}"
VARIANTS="${VARIANTS:-legacy,paper,cusparse}"
NS="${NS:-16,128,512}"
MODE="${MODE:-counters}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

MATRIX="$(sed -n "$((TASK + 1))p" "$MANIFEST")"
[ -n "$MATRIX" ] || { echo "no manifest line $((TASK + 1))"; exit 1; }
NAME="$(basename "$MATRIX" .csrbin)"
BEST="${BEST_DIR:-results/best_configs}/$NAME.txt"
if [ -n "${BEST_DIR:-}" ] && [ ! -e "$BEST" ]; then echo "no $BEST yet"; exit 1; fi
[ -s "$BEST" ] && VARIANTS="$VARIANTS,$(paste -sd, "$BEST")"
OUTDIR="results/raw/$EXP"
mkdir -p "$OUTDIR"
STEM="$OUTDIR/ncu_${MODE}_${NAME}"
if [ -s "$STEM.csv" ]; then echo "$STEM.csv exists, skipping"; exit 0; fi

case "$MODE" in
  counters) NCU_ARGS=(--metrics "$(grep -vE '^\s*(#|$)' scripts/profile/metrics.txt | paste -sd, -)") ;;
  warm)     NCU_ARGS=(--metrics "$(grep -vE '^\s*(#|$)' scripts/profile/metrics.txt | paste -sd, -)" --cache-control none) ;;
  full)     NCU_ARGS=(--set full --import-source yes) ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac

echo "task $TASK: $EXP/$MODE $NAME on $(hostname); variants: $VARIANTS"
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-16}"
ncu --profile-from-start off "${NCU_ARGS[@]}" --nvtx --print-nvtx-rename kernel -f -o "$STEM" \
    ./build-arc/bench_gpu --matrix "$MATRIX" --N "$NS" --variants "$VARIANTS" --profile \
    --exp "$EXP" --device-name 5060 --out "$STEM.bench.csv" || { echo "ncu failed"; exit 1; }
ncu --import "$STEM.ncu-rep" --print-nvtx-rename kernel --csv --page raw > "$STEM.csv.part" && mv "$STEM.csv.part" "$STEM.csv"
echo "profiled $(($(wc -l < "$STEM.csv") - 2)) kernels -> $STEM.csv"
