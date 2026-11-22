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
# dgSPARSE's NNZBALANCE algorithms crashed one process (illegal address, roadNet-CA N=32, job 344986), so they run in a
# second process per matrix, with cusparse and auto again so every comparison stays within one process.
# Root causes (345157): dgSPARSE's gespmm_v2 csrSpmmMrgVector (used for power-of-two N <= 32) computes
# `int tid = NT * blockIdx.x + threadIdx.x`, which overflows past 2^31 threads; Sputnik's DenseTile scales column
# indices by N * 4 bytes in int, so it reads garbage once K * N >= 2^29 (status `wrong`, not timed). In G11nnz, N = 32
# goes last so a crash there costs no other N.
VA="cusparse,dgsparse_default,dgsparse_seq_row,dgsparse_par_row,dgsparse_rc_row,sputnik,auto"
VB="cusparse,dgsparse_seq_nnz,dgsparse_par_nnz,dgsparse_rc_nnz,auto"
# the smoke block, shared by `build` and `smoke` (runs inside a job, after env_arc.sh)
SMOKE="
rm -rf results/raw/G11_smoke
mkdir -p results/raw/G11_smoke
for m in cora web-Google roadNet-CA; do
  p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
  ./build-arc-ext/bench_gpu --matrix \"\$p\" --N 16,32,128,512 --variants $VA --timing warm,graph --exp G11_smoke \
    --device-name 5060 --out results/raw/G11_smoke/gpu_\$m.csv
  ./build-arc-ext/bench_gpu --matrix \"\$p\" --N 16,32,128,512 --variants $VB --timing warm,graph --exp G11_smoke \
    --device-name 5060 --out results/raw/G11_smoke/gpu_\${m}_nnz.csv || echo \"nnz-balanced process aborted on \$m\"
done
# root cause of the roadNet-CA crash (Nov 22, 344986): one launch under memcheck
p=\$(grep -m1 \"/roadNet-CA\\.csrbin\$\" $MAN)
compute-sanitizer --tool memcheck --print-limit 5 ./build-arc-ext/bench_gpu --matrix \"\$p\" --N 32 \
  --variants dgsparse_par_nnz --warmup 0 --trials 1 --exp G11_smoke --device-name 5060 --out results/raw/G11_smoke/sanitizer.csv 2>&1 | tail -40 || true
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
    a=$(EXP=G11 MANIFEST="$MAN" BUILD=build-arc-ext VARIANTS="$VA" NS="32,128,512" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-G11 scripts/slurm/gpu_array.sbatch)
    b=$(EXP=G11nnz MANIFEST="$MAN" BUILD=build-arc-ext VARIANTS="$VB" NS="128,512,32" \
        sbatch --parsable --export=ALL --dependency=afterany:"${a%%;*}" --array="0-$((n - 1))%9" -J gespmm-G11n \
        scripts/slurm/gpu_array.sbatch)
    echo "G11 ${a%%;*}, G11nnz ${b%%;*}" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
