#!/usr/bin/env bash
# T4 (docs/review/FINISH.md): a selector trained on the RTX 2080 Super, chained behind the Z2S sweep.
#   DEP=<Z2S job id> bash scripts/sprint/t4_2080.sh      (ARC login node, from ~/gespmm-retuned; submits only)
# (1) train (CPU node): train_selector.py on Z2S rows of the 2080 Super, 5060 train split -> sel_train_2080/
#     (+ the 5060 train-split rulebook and test list, copied from sel_train_pro6000 as for the PRO 6000 selector)
# (2) build build-arc-sel2080 against it on c22, test_selector / test_rulebook, kernel SASS hash vs the final build
# (3) HS: the same-run headline on all 118 (paper, cusparse, selector, rulebook, auto) with the new build
# Training starts after the sweep ends whatever its exit state (afterany); build and HS need the step before (afterok).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
: "${DEP:?set DEP to the Z2S job id}"
mkdir -p logs
D=results/campaign/final/sel_train_2080
P=results/campaign/final/sel_train_pro6000
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
a=$(sbatch --parsable --dependency="afterany:$DEP" -J gespmm-T4train -p turin -x "c[4-10,27,29,50-53,58-59]" -N 1 -c 4 \
    -t 00:30:00 -o logs/t4train_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
mkdir -p $D
python scripts/analysis/train_selector.py --exp-prefix Z2S --device 2080 --model train \
  --header $D/selector_generated.hpp --cases $D/selector_cases.inc --out results/analysis/selector_2080
cp $P/rulebook_generated.hpp $P/rulebook_cases.inc $P/test_matrices.txt $D/
ls -l $D")
b=$(sbatch --parsable --dependency="afterok:${a%%;*}" -J gespmm-T4build -p rtx2080super -N 1 --exclusive -t 01:00:00 \
    -o logs/t4build_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
BUILD_DIR=build-arc-sel2080 bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR=\$(pwd)/$D
build-arc-sel2080/test_selector
build-arc-sel2080/test_rulebook
h() { cuobjdump -sass \$1 | sed -E s/_GLOBAL__N__[0-9a-f_]+/_ANON_/g | md5sum | cut -c1-32; }
echo sel2080 \$(h build-arc-sel2080/bench_gpu)
echo selpro \$(h build-arc-selpro/bench_gpu)")
n=$(wc -l < "$MAN")
c=$(EXP=HS MANIFEST="$MAN" BUILD=build-arc-sel2080 VARIANTS=paper,cusparse,selector,rulebook,auto NS=16,32,64,128,256,512 \
    EXTRA="" DEVICE_NAME=2080 sbatch --parsable --export=ALL --dependency="afterok:${b%%;*}" -p rtx2080super \
    --array="0-$((n - 1))%1" -J gespmm-HS scripts/slurm/gpu_array.sbatch)
echo "T4 train ${a%%;*}  build ${b%%;*}  HS ${c%%;*}"
