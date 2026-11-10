#!/usr/bin/env bash
# The TRAIN step of campaign nov2026 (docs/PHASE3_IMPLEMENTATION.md section 8), the command of the Slurm step
# that `scripts/run_nov2026.sh phase2` submits (the training logic of run_all.sh phase2, plus the rulebook):
#   P=<experiment prefix: "" or mini_>  CDIR=results/campaign/<run id>  [MINI=1]  bash scripts/slurm/nov_train.sh
# 1. kNN selector and rulebook trained on the Y2 training split only -> $CDIR/sel_train, build-arc-seltrain
#    built against both (-DGESPMM_SELECTOR_DIR), test_selector / test_rulebook run there. Y10 (phase 3)
#    measures this build on the held-out matrices.
# 2. Both trained on all Y2 matrices (the deployed models). Real run: written to include/ + tests/, build-arc
#    rebuilt, ctest -R "selector|rulebook" (pull and commit the changed files afterwards). MINI=1: written to
#    $CDIR/sel_all instead, never into include/ (phase 3 points Y11 at it with GESPMM_SELECTOR_DIR).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env_arc.sh >/dev/null 2>&1 || true
P="${P:-}"
CDIR="${CDIR:?CDIR=results/campaign/<run id>}"
MINI="${MINI:-0}"
PY=python3
MERGE_DATA="results/raw/${P}Y2/gpu_*.csv"   # the merge cells of R1: Y2's merge and row-split rows

echo "== training split only"
ST="$CDIR/sel_train"
mkdir -p "$ST"
$PY scripts/analysis/train_selector.py --exp-prefix "${P}Y" --model train \
  --header "$ST/selector_generated.hpp" --out "$ST" > "$ST/train.log"
sed -n '1,14p' "$ST/train.log"
$PY scripts/analysis/train_rules.py --exp-prefix "${P}Y" --model train --merge-split --r1-row knn --merge-data "$MERGE_DATA" \
  --header "$ST/rulebook_generated.hpp" --cases "$ST/rulebook_cases.inc" --out "$ST/rulebook" > "$ST/train_rules.log"
sed -n '1,12p' "$ST/train_rules.log"
BUILD_DIR=build-arc-seltrain bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR="$(pwd)/$ST"
build-arc-seltrain/test_selector
build-arc-seltrain/test_rulebook

echo "== all matrices (the deployed models)"
if [ "$MINI" = 1 ]; then  # the rehearsal must not replace the committed models
  SA="$CDIR/sel_all"
  mkdir -p "$SA"
  $PY scripts/analysis/train_selector.py --exp-prefix "${P}Y" --model all \
    --header "$SA/selector_generated.hpp" --out "$SA" > "$SA/train.log"
  $PY scripts/analysis/train_rules.py --exp-prefix "${P}Y" --model all --r1-row knn --merge-data "$MERGE_DATA" \
    --header "$SA/rulebook_generated.hpp" --cases "$SA/rulebook_cases.inc" --out "$SA/rulebook" > "$SA/train_rules.log"
else
  $PY scripts/analysis/train_selector.py --exp-prefix "${P}Y" --model all > "$CDIR/train_all.log"
  $PY scripts/analysis/train_rules.py --exp-prefix "${P}Y" --model all --r1-row knn --merge-data "$MERGE_DATA" > "$CDIR/train_rules_all.log"
  bash scripts/arc/build.sh
  (cd build-arc && ctest -R "selector|rulebook" --output-on-failure | tail -3)
  echo "include/{selector,rulebook}_generated.hpp and tests/{selector,rulebook}_cases.inc changed: pull them to the Mac"
  echo "(bash scripts/sync_arc.sh --pull) and commit."
fi
