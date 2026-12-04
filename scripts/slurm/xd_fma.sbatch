#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o logs/xd_%x_%j.out
# XD (D-221 test D): measured FP32 FMA peak of one GPU (explainer page 3: "we did not measure or cite a GPU compute peak").
#   sbatch -J gespmm-XD -p rtx5060ti16g -t 00:15:00 scripts/slurm/xd_fma.sbatch
# Builds tools/fma_peak.cu on the node into /tmp/gespmm_xd (nvcc -arch=native, falls back to -gencode for the node's compute
# capability), runs it once, writes results/raw/XD/fma_<device>.csv (header + one row:
# device,sms,clock_mhz_measured,tflops_measured,tflops_theoretical). Verdict D1 is printed by scripts/analysis/xd_analysis.py.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
source scripts/slurm/gpu_check.sh
OUT=results/raw/XD
mkdir -p "$OUT"
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
DEV=${DEV:-$(echo "$NAME" | tr -c 'A-Za-z0-9\n' '_' | tr -s '_' | sed 's/^_//; s/_$//')}
echo "$(date -Is) $(hostname) PART=${SLURM_JOB_PARTITION:-?} device=$NAME"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,compute_cap --format=csv,noheader

rm -rf /tmp/gespmm_xd
mkdir -p /tmp/gespmm_xd
if ! nvcc -O3 -std=c++17 -arch=native tools/fma_peak.cu -o /tmp/gespmm_xd/fma_peak; then
  CC_=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
  echo "nvcc -arch=native failed; falling back to sm_$CC_"
  if ! nvcc -O3 -std=c++17 -gencode "arch=compute_$CC_,code=sm_$CC_" tools/fma_peak.cu -o /tmp/gespmm_xd/fma_peak; then
    echo "XD: build failed"
    rm -rf /tmp/gespmm_xd
    exit 4
  fi
fi
/tmp/gespmm_xd/fma_peak > "$OUT/fma_$DEV.csv"
rc=$?
cat "$OUT/fma_$DEV.csv"
rm -rf /tmp/gespmm_xd
if [ $rc -ne 0 ]; then echo "XD: fma_peak failed rc=$rc"; exit $rc; fi
touch "$OUT/DONE_$DEV"
echo "$(date -Is) done"
