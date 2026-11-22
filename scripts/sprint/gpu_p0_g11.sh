#!/usr/bin/env bash
# GPU part, P1, G11 (docs/review/G11_SPEC.md): dgSPARSE and Sputnik as extra baselines in bench_gpu, all 118 nov2026 matrices.
#   bash scripts/sprint/gpu_p0_g11.sh build     one job: per-thread-stream libgespmm.a (if needed), build-arc-ext, ctest, smoke
#   bash scripts/sprint/gpu_p0_g11.sh smoke     3 matrices, cusparse/dgsparse/sputnik/auto (results/raw/G11_smoke)
#   bash scripts/sprint/gpu_p0_g11.sh full      the array over all 118 (results/raw/G11), with build-arc-ext as built
# (ARC login node, after scripts/sync_arc.sh; submits only)
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
# the smoke block, shared by `build` and `smoke` (runs inside a job, after env_arc.sh)
SMOKE="
mkdir -p results/raw/G11_smoke
for m in cora web-Google roadNet-CA; do
  p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
  ./build-arc-ext/bench_gpu --matrix \"\$p\" --N 16,32,128,512 --variants cusparse,dgsparse,sputnik,auto --timing warm,graph --exp G11_smoke \
    --device-name 5060 --out results/raw/G11_smoke/gpu_\$m.csv
done
python - <<'PY'
import csv, glob
cols = ['matrix', 'variant', 'N', 'timing_mode', 'time_ms_med', 'correct', 'status', 'preprocess_ms']
for f in sorted(glob.glob('results/raw/G11_smoke/gpu_*.csv')):
    for r in csv.DictReader(open(f)):
        print(' '.join(str(r.get(c, '?'))[:22].ljust(14) for c in cols))
PY"
case "${1:-}" in
  build)
    j=$(sbatch --parsable -J gespmm-G11b -p rtx5060ti16g -N 1 --exclusive -t 00:45:00 -o logs/g11build_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
DG=\$HOME/gespmm-ext/dgsparse/src/ge-spmm
if [ ! -f \$DG/.ptds ]; then
  (cd \$DG && make clean && make NVCC_FLAGS=\"-O3 -std=c++17 -Xcompiler -fPIC --default-stream per-thread -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120\" && touch .ptds)
fi
BUILD_DIR=build-arc-ext bash scripts/arc/build.sh -DGESPMM_DGSPARSE_DIR=\$HOME/gespmm-ext/dgsparse -DGESPMM_SPUTNIK_DIR=\$HOME/gespmm-ext/sputnik
ctest --test-dir build-arc-ext --output-on-failure -R 'kernels|smoke' || echo 'ctest reported failures'
$SMOKE")
    echo "G11 build ${j%%;*}" ;;
  smoke)
    j=$(sbatch --parsable -J gespmm-G11s -p rtx5060ti16g -N 1 --exclusive -t 00:45:00 -o logs/g11smoke_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
$SMOKE")
    echo "G11 smoke ${j%%;*}" ;;
  full)
    n=$(wc -l < "$MAN")
    a=$(EXP=G11 MANIFEST="$MAN" BUILD=build-arc-ext VARIANTS="cusparse,dgsparse,sputnik,auto" NS="32,128,512" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-G11 scripts/slurm/gpu_array.sbatch)
    echo "G11 ${a%%;*}" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
