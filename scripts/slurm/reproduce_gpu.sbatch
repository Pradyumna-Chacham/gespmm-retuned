#!/usr/bin/env bash
#SBATCH -J gespmm-chk-gpu
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o logs/chk_gpu_%j.out
# Reproduction check, step 2 (GPU): build in node-local space with the selector trained on the train split
# (the build behind our held-out headline runs H1-H3), run the quick tests, then bench_gpu on every matrix in
# $RUN/manifest.txt. Normally submitted by scripts/reproduce/run_check.sh, which sets RUN.
# The build targets sm_120 only (the 5060 Ti); the other architectures do not change what runs there.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${RUN:?RUN must be set (use scripts/reproduce/run_check.sh)}"
set +eu; source scripts/env_arc.sh >/dev/null 2>&1; source scripts/slurm/gpu_check.sh; set -eu
echo "$(date -Is) $(hostname) gpu step, RUN=$RUN"
{ hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader; } | tr '\n' ' ' > "$RUN/gpu_node.txt"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw --format=csv

B="${TMPDIR:-/tmp}/gespmm_check_${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$B"' EXIT
SEL="$(pwd)/results/campaign/final/sel_train"
[ -s "$SEL/selector_generated.hpp" ] || { echo "missing $SEL"; exit 1; }
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DGESPMM_SELECTOR_DIR="$SEL" | grep -E "MKL|GPU targets|Selector|Error" || true
cmake --build "$B" -j "$(nproc)" --target bench_gpu test_smoke test_selector test_rulebook test_merge_path test_csr test_reference
(cd "$B" && ctest -R "smoke|selector|rulebook|merge_path|csr|reference" --output-on-failure)
touch "$RUN/DONE_gpu_tests"

export OMP_NUM_THREADS=16
while read -r m; do
  [ -n "$m" ] || continue
  n="$(basename "$m" .csrbin)"
  rm -f "$RUN/gpu_$n.csv"
  "$B/bench_gpu" --matrix "$m" --N 16,32,64,128,256,512 --variants legacy,paper,cusparse,auto --timing warm \
    --exp CHK --device-name 5060 --out "$RUN/gpu_$n.csv" || echo "bench_gpu failed on $n"
done < "$RUN/manifest.txt"
touch "$RUN/DONE_gpu"
echo "$(date -Is) done"
