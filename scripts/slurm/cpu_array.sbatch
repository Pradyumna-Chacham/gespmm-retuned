#!/usr/bin/env bash
#SBATCH -J gespmm-cpu
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 08:00:00
#SBATCH -o logs/cpu_%A_%a.out
# CPU (OpenMP + MKL) runs, one matrix per array task. Runs on the RTX 5060 Ti nodes on purpose:
# their host CPU (AMD EPYC 9115) is the machine the GPU results come from (decision D-071);
# the `turin` partition also contains other node types. --exclusive keeps other jobs off the cores.
#   mkdir -p logs
#   sbatch --array=0-$(($(wc -l < MANIFEST) - 1))%7 --export=ALL scripts/slurm/cpu_array.sbatch   # after: export EXP=X7
#
# Environment overrides: set them in the shell, then submit with --export=ALL, e.g.
#   EXP=X2 NS=16,128,512 EXTRA="--autotune" sbatch --array=... --export=ALL <this script>
# (never --export=ALL,NS=16,128: sbatch splits --export on commas and keeps only NS=16)
#   EXP        experiment id, also the results subdirectory   (default: X7)
#   VARIANTS   bench_cpu --variants                          (default: default,sched,blocked,simd)
#   NS         bench_cpu --N                                 (default: 16,32,64,128,256,512)
#   THREADS    bench_cpu --threads                           (default: 16)
#   EXTRA      more bench_cpu flags
#   MANIFEST   matrix list under $HOME                       (default: ~/gespmm-data/manifest.txt)
#   BIND       OMP_PROC_BIND (default: close, as env_arc.sh; spread for C4)
#   PERF_FREQ=1  wrap the run in perf stat cycles,task-clock -> <csv>.freq (C11: effective GHz)
# Re-submitting is safe: finished matrices (<csv>.done) are skipped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
export OMP_PROC_BIND="${BIND:-close}"  # env_arc.sh sets close; BIND overrides it after sourcing

MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifest.txt}"
EXP="${EXP:-X7}"
VARIANTS="${VARIANTS:-default,sched,blocked,simd}"
NS="${NS:-16,32,64,128,256,512}"
THREADS="${THREADS:-16}"
EXTRA="${EXTRA:-}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

MATRIX="$(sed -n "$((TASK + 1))p" "$MANIFEST")"
[ -n "$MATRIX" ] || { echo "no manifest line $((TASK + 1))"; exit 1; }
NAME="$(basename "$MATRIX" .csrbin)"
OUTDIR="results/raw/$EXP"
mkdir -p "$OUTDIR"

echo "task $TASK: $EXP $NAME on $(hostname), $(lscpu | sed -n 's/^Model name: *//p'), OMP_PROC_BIND=$OMP_PROC_BIND"
pre=()
[ "${PERF_FREQ:-0}" = 1 ] && pre=(perf stat -x, -e cycles,task-clock -o "$OUTDIR/cpu_${NAME}.freq")
# shellcheck disable=SC2086
"${pre[@]}" "./${BUILD:-build-arc}/bench_cpu" --matrix "$MATRIX" --N "$NS" --variants "$VARIANTS" --threads "$THREADS" \
  --exp "$EXP" --skip-existing $EXTRA --out "$OUTDIR/cpu_${NAME}.csv"
