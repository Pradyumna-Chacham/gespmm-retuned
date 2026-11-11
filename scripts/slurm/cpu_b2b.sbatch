#!/usr/bin/env bash
#SBATCH -J gespmm-cpub2b
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o logs/cpu_b2b_%j.out
# B2b short-row packing measurement (docs/PHASE3_IMPLEMENTATION.md 5.2b): builds once, then runs
# cpu_perf.sbatch's body twice, with the two environments of the spec.
#   Run 1 (16 threads): the +pk<R> labels against their bases and MKL, results/raw/B2b
#   Run 2 (1 thread, serial and no OpenMP spin-waiting in the counts): results/raw/B2b_t1
#   mkdir -p logs && sbatch scripts/slurm/cpu_b2b.sbatch
# Re-submitting is safe (cpu_perf.sbatch skips finished rows). Then pull results/raw/B2b* to the Mac and run:
#   python scripts/analysis/cpu_perf.py --raw results/raw/B2b --out results/analysis/cpu_perf_b2b
#   python scripts/analysis/cpu_perf.py --raw results/raw/B2b_t1 --out results/analysis/cpu_perf_b2b_t1
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
[ "${SKIP_BUILD:-0}" = 1 ] || BUILD_DIR="${BUILD:-build-arc}" bash scripts/arc/build.sh || { echo "build failed"; exit 1; }
export SKIP_BUILD=1

echo "== run 1: 16 threads"
(
  export OUTDIR=results/raw/B2b EXP=B2b THREADS=16
  export MATRICES="email-EuAll roadNet-CA cora web-Google grid_d4_cov0 grid_d4_cov4"
  export VARIANTS="omp:static:0 omp:static:0+pk1 omp:static:0+pk2 omp:static:0+pk4 omp:dynamic:64 omp:dynamic:64+pk4 merge merge+pk4 mkl"
  export PERF_NS="16 32" NS=16,32,64
  bash scripts/slurm/cpu_perf.sbatch
) || echo "run 1 exited with $?"

echo "== run 2: 1 thread"
(
  export OUTDIR=results/raw/B2b_t1 EXP=B2b_t1 THREADS=1
  export MATRICES="email-EuAll roadNet-CA cora web-Google grid_d4_cov0 grid_d4_cov4"
  export VARIANTS="serial omp:static:0 omp:static:0+pk4 mkl"
  export PERF_NS="16" NS=16,32
  bash scripts/slurm/cpu_perf.sbatch
) || echo "run 2 exited with $?"
