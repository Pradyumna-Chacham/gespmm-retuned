#!/usr/bin/env bash
# GPU part, P0, G5 (docs/review/GPU.md): STREAM-style GPU memory bandwidth with a footprint sweep (tools/gpu_bandwidth.cu).
#   bash scripts/sprint/gpu_p0_g5.sh            (on the ARC login node, after scripts/sync_arc.sh; submits only)
# One exclusive job per GPU partition (rtx5060ti16g, rtx4060ti16g, rtx6000); each builds with CUDA 12.9 (scripts/env_arc.sh),
# runs the 1 MiB..1 GiB sweep and writes results/raw/G5/<partition>.csv plus <partition>.env.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
for part in ${PARTS:-rtx5060ti16g rtx4060ti16g rtx6000}; do   # PARTS="..." to re-run a subset
  j=$(sbatch --parsable -J gespmm-G5-$part -p $part -N 1 --exclusive -t 00:30:00 -o logs/g5_%j.out --wrap '
set -uo pipefail
PART='$part'
source scripts/env_arc.sh >/dev/null 2>&1
OUT=results/raw/G5; mkdir -p $OUT build-arc
{ date -Is; hostname; git rev-parse --short HEAD 2>/dev/null; nvcc --version | tail -1; nvidia-smi --query-gpu=name,driver_version,clocks.max.memory --format=csv,noheader; } > $OUT/$PART.env.txt
nvcc -O3 -std=c++17 \
  -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
  tools/gpu_bandwidth.cu -o build-arc/gpu_bandwidth_$PART || { echo "build failed"; exit 1; }
./build-arc/gpu_bandwidth_$PART > $OUT/$PART.csv || echo "run failed"
cat $OUT/$PART.csv')
  echo "G5 $part ${j%%;*}"
done
