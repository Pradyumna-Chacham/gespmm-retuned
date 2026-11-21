#!/usr/bin/env bash
# GPU part, P0 (docs/review/GPU.md): Z1 = G1 + G2 + G3 in one same-run job per matrix, on v1.9-baseline.
#   bash scripts/sprint/gpu_p0_z1.sh            (on the ARC login node, after scripts/sync_arc.sh; submits only)
# 1. ZBUILD (one node): build-arc (deployed headers) and build-arc-seltrain (selector + rulebook trained on the
#    Y2 training split only, results/campaign/nov2026/sel_train), plus their selector / rulebook tests.
# 2. Z1 array over all 118 nov2026 matrices with build-arc-seltrain, so `auto` / selector / rulebook are
#    held-out on the 27 seltest matrices (in-sample on the rest, reported separately):
#      legacy (authors' kernels), paper, cusparse (4 algorithms), selector, rulebook, auto,
#      + each matrix's Y2 best configs (BEST_DIR) for G2's confirmation re-timing,
#      timing warm + cold (L2 flushed) + graph (CUDA graph), all in one process per matrix (G1).
# Results: results/raw/Z1/. Re-submitting is safe (finished matrices are skipped).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
CDIR=results/campaign/nov2026
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
[ -s "$MAN" ] && [ -d "$CDIR/sel_train" ] && [ -d "$CDIR/best_configs" ] || { echo "missing nov2026 inputs"; exit 1; }
n=$(wc -l < "$MAN")

b=$(sbatch --parsable -J gespmm-ZBUILD -p rtx5060ti16g -N 1 --exclusive -t 00:45:00 -o logs/zbuild_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
bash scripts/arc/build.sh
BUILD_DIR=build-arc-seltrain bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR=\$(pwd)/$CDIR/sel_train
build-arc-seltrain/test_selector && build-arc-seltrain/test_rulebook
echo built \$(git rev-parse --short HEAD)")

a=$(EXP=Z1 MANIFEST="$MAN" BUILD=build-arc-seltrain BEST_DIR="$CDIR/best_configs" \
    VARIANTS="legacy,paper,cusparse,selector,rulebook,auto" NS="16,32,64,128,256,512" \
    EXTRA="--timing cold,graph" \
    sbatch --parsable --export=ALL --dependency="afterok:${b%%;*}" --array="0-$((n - 1))%9" \
    -J gespmm-Z1 scripts/slurm/gpu_array.sbatch)
echo "ZBUILD ${b%%;*}  Z1 ${a%%;*} (array 0-$((n - 1)), 9 at a time)"
