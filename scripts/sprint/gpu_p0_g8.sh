#!/usr/bin/env bash
# GPU part, P0, G8 (docs/review/GPU.md): does D-182's "Blackwell gap = nvcc code generation" hold under CUDA 13?
#   bash scripts/sprint/gpu_p0_g8.sh            (on the ARC login node, after scripts/sync_arc.sh; submits only)
# Builds tools/legacy_ablation.cu with CUDA 12.9 (nvhpc 25.5, as D-181) and CUDA 13.0 (nvhpc 25.9) for sm_120,
# counts LDG / FFMA per kernel in each SASS, and runs both binaries on D-181's 8 matrices on one 5060 Ti node.
# Results: results/raw/G8/{cu129,cu130}/{ablation.csv,sass_counts.txt}, env.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
j=$(sbatch --parsable -J gespmm-G8 -p rtx5060ti16g -N 1 --exclusive -t 01:00:00 -o logs/g8_%j.out --wrap '
set -uo pipefail
OUT=results/raw/G8; mkdir -p $OUT build-g8
MATS=amazon0601,cit-Patents,com-Youtube,cora,email-EuAll,roadNet-CA,web-Google,wiki-Talk
{ date -Is; hostname; git rev-parse --short HEAD; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $OUT/env.txt
for v in 129:25.5:12.9 130:25.9:13.0; do
  IFS=: read tag hpc cu <<< "$v"
  NV=/opt/nvidia/hpc_sdk/Linux_x86_64/$hpc/cuda/$cu/bin
  mkdir -p $OUT/cu$tag
  $NV/nvcc --version | tail -1 >> $OUT/env.txt
  $NV/nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude -Igpu tools/legacy_ablation.cu -o build-g8/legacy_ablation_cu$tag \
    || { echo "build cu$tag failed"; continue; }
  # per-kernel LDG / FFMA counts in the SASS (same method as D-181 / D-182)
  $NV/cuobjdump -sass build-g8/legacy_ablation_cu$tag | awk "
    /Function :/ { if (f) print f, \"LDG=\" l, \"FFMA=\" m; f=\$0; sub(/.*Function : /, \"\", f); l=0; m=0; next }
    /LDG/ { l++ } /FFMA/ { m++ }
    END { if (f) print f, \"LDG=\" l, \"FFMA=\" m }" | (command -v c++filt >/dev/null && c++filt || cat) > $OUT/cu$tag/sass_counts.txt
  LD_LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/$hpc/cuda/$cu/lib64:${LD_LIBRARY_PATH:-} \
    ./build-g8/legacy_ablation_cu$tag --manifest $HOME/gespmm-data/manifest.txt --matrices $MATS --N 16,32,64,128,512 \
    > $OUT/cu$tag/ablation.csv || echo "run cu$tag failed"
done
echo done')
echo "G8 ${j%%;*}"
