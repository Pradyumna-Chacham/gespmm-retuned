#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o logs/h3m_%x_%j.out
# H3M: why is the skew penalty mostly a GPU effect? (explainer page 10 / report H3, D-178; tests the stated mechanism)
#   sbatch -J gespmm-H3Mg -p rtx5060ti16g -t 01:30:00 --export=ALL,PART=gpu scripts/slurm/h3m.sbatch
#   sbatch -J gespmm-H3Mc -p turin -x "c[4-10,27,29,50-53,58-59]" -t 04:00:00 --export=ALL,PART=cpu scripts/slurm/h3m.sbatch
# Matrices: the synthetic grid at d = 4..128 and CoV 0, 1, 4, 16 (same nnz per d, only the row-length skew changes).
# cpu: bench_cpu static / dynamic row split and merge, at 1 thread (no imbalance possible: the per-core cost of long
#      rows) and 16 threads; the `imbalance` column (max / mean per-thread work time) gives the idle share 1 - 1/imb.
# gpu: (1) timing of a fixed row split, a fixed merge path, auto and cusparse in one process;
#      (2) per-warp timelines (--trace) of the row split and merge path: per-SM busy time and the tail;
#      (3) ncu counters: SM active cycles max / avg / min (SM idle share) and threads per warp instruction (lane use).
# Results: results/raw/H3M/{cpu_,gpu_}<matrix>.csv, trace/, ncu_<matrix>.csv
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
OUT=results/raw/H3M
mkdir -p "$OUT/trace"
NS=16,128,512
ROW=crc_cf1_rpb4_v1
MERGE=crc_cf2_rpb4_v1_ldg1_sw0_mp128
MATS=$(grep -E "/grid_d[0-9]+_cov(0|1|4|16)\.csrbin$" "$HOME/gespmm-data/manifests/nov2026/all.txt")
echo "$(date -Is) $(hostname) $(git rev-parse --short HEAD) PART=${PART:-?} $(echo "$MATS" | wc -l) matrices"
case "${PART:-}" in
  cpu)
    lscpu | sed -n 's/^Model name: *//p'
    export OMP_PROC_BIND=close OMP_PLACES=cores
    for m in $MATS; do
      n=$(basename "$m" .csrbin)
      ./build-arc/bench_cpu --matrix "$m" --N "$NS" --variants omp:static:0,omp:dynamic:64,merge --threads 1,16 \
        --exp H3M --out "$OUT/cpu_$n.csv" || echo "cpu $n failed"
    done ;;
  gpu)
    source scripts/slurm/gpu_check.sh
    nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
    export OMP_NUM_THREADS=16
    MET=gpu__time_duration.sum,sm__cycles_active.max,sm__cycles_active.avg,sm__cycles_active.min,sm__cycles_elapsed.avg
    MET=$MET,smsp__thread_inst_executed_per_inst_executed.ratio,sm__warps_active.avg.pct_of_peak_sustained_active
    MET=$MET,launch__grid_size,launch__waves_per_multiprocessor
    # traces (~70 MB per matrix) and .ncu-rep files stay on the node's local disk (home quota); only CSVs come back
    rm -rf /tmp/gespmm_h3m
    mkdir -p /tmp/gespmm_h3m/trace
    for m in $MATS; do
      n=$(basename "$m" .csrbin)
      ./build-arc/bench_gpu --matrix "$m" --N "$NS" --variants "cusparse,auto,$ROW,$MERGE" --timing warm \
        --exp H3M --device-name 5060 --out "$OUT/gpu_$n.csv" || echo "timing $n failed"
      ./build-arc/bench_gpu --matrix "$m" --N "$NS" --variants "$ROW,$MERGE" --trace /tmp/gespmm_h3m/trace \
        --exp H3M --device-name 5060 --out "/tmp/gespmm_h3m/trace_$n.csv" || echo "trace $n failed"
      ncu --profile-from-start off --metrics "$MET" --nvtx --print-nvtx-rename kernel -f -o "/tmp/gespmm_h3m/ncu_$n" \
        ./build-arc/bench_gpu --matrix "$m" --N "$NS" --variants "$ROW,$MERGE" --profile \
        --exp H3M --device-name 5060 --out "/tmp/gespmm_h3m/ncu_$n.bench.csv" >/dev/null || echo "ncu $n failed"
      ncu --import "/tmp/gespmm_h3m/ncu_$n.ncu-rep" --print-nvtx-rename kernel --csv --page raw > "$OUT/ncu_$n.csv" \
        || echo "ncu import $n failed"
    done
    python -c "import sys; sys.path.insert(0, 'scripts/analysis'); from ana import trace as T; T.load_all('/tmp/gespmm_h3m/trace').drop(columns='path').to_csv('$OUT/traces.csv', index=False)" \
      || echo "trace summary failed"
    rm -rf /tmp/gespmm_h3m ;;
  *) echo "set PART=cpu or PART=gpu"; exit 2 ;;
esac
touch "$OUT/DONE_${PART}"
echo "$(date -Is) done"
