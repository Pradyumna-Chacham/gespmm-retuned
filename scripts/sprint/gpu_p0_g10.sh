#!/usr/bin/env bash
# GPU part, P0, G10 (docs/review/GPU.md): column-major cuSPARSE vs row-major, same run, all 118 nov2026 matrices.
#   bash scripts/sprint/gpu_p0_g10.sh smoke     build build-arc + tests, then 3 matrices (results/raw/G10_smoke)
#   bash scripts/sprint/gpu_p0_g10.sh full      the array over all 118 (results/raw/G10), with build-arc as built
# (ARC login node, after scripts/sync_arc.sh; submits only)
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
case "${1:-}" in
  smoke)
    j=$(sbatch --parsable -J gespmm-G10s -p rtx5060ti16g -N 1 --exclusive -t 00:45:00 -o logs/g10smoke_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
bash scripts/arc/build.sh
ctest --test-dir build-arc --output-on-failure -R 'kernels|smoke' || echo 'ctest reported failures'
mkdir -p results/raw/G10_smoke
for m in cora web-Google roadNet-CA; do
  p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
  ./build-arc/bench_gpu --matrix \"\$p\" --N 16,128,512 --variants cusparse,cusparse_col --exp G10_smoke \
    --device-name 5060 --out results/raw/G10_smoke/gpu_\$m.csv
done
cut -d, -f16,24,25,30,31,61 results/raw/G10_smoke/gpu_*.csv | column -t -s, | head -40")
    echo "G10 smoke ${j%%;*}" ;;
  full)
    n=$(wc -l < "$MAN")
    a=$(EXP=G10 MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,cusparse_col" NS="16,32,64,128,256,512" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-G10 scripts/slurm/gpu_array.sbatch)
    echo "G10 ${a%%;*}" ;;
  *) sed -n '2,5p' "$0"; exit 2 ;;
esac
