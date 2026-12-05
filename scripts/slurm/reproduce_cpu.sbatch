#!/usr/bin/env bash
#SBATCH -J gespmm-chk-cpu
#SBATCH -p turin
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o logs/chk_cpu_%j.out
# Reproduction check, step 2 (CPU): build in node-local space, run test_cpu, then bench_cpu (16 threads) on every
# matrix in $RUN/manifest.txt. AOCL-Sparse rows appear only if AOCL is installed under ~/aocl (scripts/arc/build_aocl.sh).
# Normally submitted by scripts/reproduce/run_check.sh, which sets RUN.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${RUN:?RUN must be set (use scripts/reproduce/run_check.sh)}"
set +eu; source scripts/env_arc.sh >/dev/null 2>&1; set -eu
echo "$(date -Is) $(hostname) cpu step, RUN=$RUN"
{ hostname; lscpu | sed -n 's/^Model name: *//p'; } | tr '\n' ' ' > "$RUN/cpu_node.txt"
cat "$RUN/cpu_node.txt"; echo

B="${TMPDIR:-/tmp}/gespmm_check_${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$B"' EXIT
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 -DGESPMM_ENABLE_CUDA=OFF | grep -E "MKL|AOCL|Error" || true
cmake --build "$B" -j "$(nproc)" --target bench_cpu test_cpu
"$B/test_cpu"
touch "$RUN/DONE_cpu_tests"

export OMP_PROC_BIND=close OMP_PLACES=cores
while read -r m; do
  [ -n "$m" ] || continue
  n="$(basename "$m" .csrbin)"
  rm -f "$RUN/cpu_$n.csv"
  "$B/bench_cpu" --matrix "$m" --N 16,32,64,128,256,512 --variants merge,mkl,aocl --threads 16 \
    --exp CHK --out "$RUN/cpu_$n.csv" || echo "bench_cpu failed on $n"
done < "$RUN/manifest.txt"
touch "$RUN/DONE_cpu"
echo "$(date -Is) done"
