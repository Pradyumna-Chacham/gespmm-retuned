#!/usr/bin/env bash
# The whole fall-break campaign from the ARC login node, in two phases (Must item I-6).
#
#   bash scripts/run_all.sh phase1 [--mini | --pilot] [--dry-run] [--allow-dirty]
#   bash scripts/run_all.sh phase2 [--mini | --pilot] [--dry-run] [--force]
#   bash scripts/status.sh [--mini]            progress, failures, flagged rows
#   bash scripts/resubmit_failed.sh [--mini]   re-queue what's missing (idempotent)
#   bash scripts/analyze.sh                    figures, tables, SUMMARY.md
#
# phase1: rebuild + login-node tests, resolve manifests, then submit (Slurm dependencies in []):
#   X1   paper reproduction: legacy0-4, our paper configs, cuSPARSE x4; energy window     all
#   X2   autotune: every valid config, swizzle top-3, LDG ablation (= X3 ablations)       all
#   BEST best configs per matrix from X2                                        [afterany X2]
#   X4   timing modes warm/cold/graph + energy: legacy CF2, ours paper CF2, cuSPARSE x4,
#        ours best (X5 launch overhead and X9 size scaling are views of these rows)  all [BEST]
#   X6   Nsight Compute counters: legacy, paper, cuSPARSE, ours best          profile [BEST]
#   X7   CPU: serial, OpenMP schedules, blocking, SIMD width, MKL; 16 threads            all
#   X8   CPU strong scaling, threads 1..16                                         scaling12
#   X12  repeatability: X1 again, replicas r1..r3 pinned to 3 different nodes  sub20 [after X1]
#   X13  cross-generation on P4000 / 2080 SUPER / A4000 / 4060 Ti: X1 variants warm+cold, and the
#        autotune sweep (X13a), on each GPU's own partition                       sub20
#   X14  vertex order (locality): autotune + references, 15 graphs x 4 numberings   [data prep]
#   X15  GPU strong scaling: best config + cuSPARSE on 8..36 SMs (green contexts) smscale8 [BEST]
#   X16  per-warp timelines of the best configs, rows unsorted and swizzled     trace6 [BEST]
#   X17  half precision: autotune + cuSPARSE with fp16 B and C                     sub20
# phase2 (after phase1 finished; checks): on the login node train the selector on the training
#   split, build build-arc-seltrain against it and submit X10 (selector on the held-out
#   matrices); then train on all matrices, install into include/, rebuild build-arc and submit
#   X11 (PyTorch GCN).
#
# --mini: the dress rehearsal (scripts/campaign.env: 5 small matrices, 3 widths, experiment ids
#   mini_X*, separate run id). --pilot: the same rehearsal at full size on 18 matrices including the
#   two largest (full widths, energy window and time limits; status.sh / resubmit_failed.sh take
#   --pilot too). --dry-run prints the sbatch lines without submitting.
# Settings: scripts/campaign.env. Bookkeeping: results/campaign/<run id>/ (see campaign_lib.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

PHASE="${1:-}"
[ "$PHASE" = phase1 ] || [ "$PHASE" = phase2 ] || { sed -n '2,30p' "$0"; exit 2; }
shift
MINI=0 PILOT=0 DRY=0 ALLOW_DIRTY=0 FORCE=0
for a in "$@"; do
  case "$a" in
    --mini) MINI=1 ;;
    --pilot) MINI=1 PILOT=1 ;;
    --dry-run) DRY=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
export MINI PILOT DRY
source scripts/env_arc.sh >/dev/null 2>&1 || true
source scripts/campaign.env
source scripts/campaign_lib.sh
submit() { submit_job "$@" > /dev/null; }  # ids go to jobs.tsv, printed as a table at the end
PY=python3
command -v sbatch >/dev/null || [ "$DRY" = 1 ] || { echo "no sbatch here: run this on the ARC login node"; exit 1; }
say() { printf '\n== %s\n' "$*"; }

manifest() {  # manifest SETFILE NAME -> path of the resolved manifest
  local out="$GESPMM_DATA/manifests/$RUN_ID/$2.txt"
  GESPMM_DATA="$GESPMM_DATA" bash scripts/profile/make_manifest.sh "$1" "$out" >&2 || { echo "manifest $2 incomplete" >&2; return 1; }
  echo "$out"
}

build_commit() { sed -n 's/.*"\(.*\)".*/\1/p' "${1:-build-arc}/generated/git_version.h" 2>/dev/null; }

# ------------------------------------------------------------------------------------ phase 1
phase1() {
  if [ "$DRY" = 1 ]; then
    CDIR=$(mktemp -d)
  else
    CDIR="results/campaign/$RUN_ID"
    if [ -s "$CDIR/jobs.tsv" ]; then
      echo "$CDIR/jobs.tsv exists: phase1 was already submitted for run $RUN_ID."
      echo "Use scripts/status.sh and scripts/resubmit_failed.sh, or set RUN_ID=... for a new campaign."
      exit 1
    fi
  fi
  mkdir -p "$CDIR"
  touch "$CDIR/jobs.tsv"
  if [ "$MINI" = 1 ] && [ "$DRY" = 0 ]; then
    # A rehearsal must run everything again: the previous one's .done files would make
    # --skip-existing skip every matrix. Its outputs move to results/archive/<its run id>/.
    local prev old
    prev=$(cat results/campaign/CURRENT_mini 2>/dev/null || echo mini-unknown)
    old=$(ls -d results/raw/mini_* 2>/dev/null || true)
    if [ -n "$old" ]; then
      mkdir -p "results/archive/$prev"
      mv $old "results/archive/$prev/"
      echo "archived the previous rehearsal's outputs to results/archive/$prev/"
    fi
  fi

  say "build ($RUN_ID)"
  if [ "$DRY" = 0 ]; then
    bash scripts/arc/build.sh
    (cd build-arc && ctest -LE "gpu|cpu" --output-on-failure | tail -3)
  fi
  local commit
  commit=$(build_commit)
  echo "binary commit: ${commit:-unknown}"
  if [[ "$commit" == *-dirty || -z "$commit" || "$commit" == unknown ]] && [ "$MINI" = 0 ] && [ "$ALLOW_DIRTY" = 0 ] && [ "$DRY" = 0 ]; then
    echo "refusing to start the real campaign from uncommitted code (commit '$commit'): commit + sync first, or --allow-dirty"
    exit 1
  fi

  say "manifests"
  local M_ALL M_SUB M_SCAL M_PROF M_TRACE M_SMS
  M_ALL=$(manifest "$SET_ALL" all)
  M_SUB=$(manifest "$SET_SUB20" sub20)
  M_SCAL=$(manifest "$SET_SCALING" scaling)
  M_PROF=$(manifest "$SET_PROFILE" profile)
  M_TRACE=$(manifest "$SET_TRACE" trace)
  M_SMS=$(manifest "$SET_SMSCALE" smscale)

  local nodes  # X12 pins one array per node: prefer idle (or "plnd": idle, earmarked for a pending job), then partly used, then busy
  nodes=$(sinfo -h -p "$PARTITION" -N -o '%N %t' 2>/dev/null | awk '$2 !~ /down|drain|fail|maint/ {
            r = ($2 ~ /idle|plnd/) ? 0 : ($2 ~ /mix/) ? 1 : 2; print r, $1 }' | sort -k1,1n -k2,2V -u | awk '{print $2}' \
          | head -"$X12_NODES" | tr '\n' ' ')
  [ -n "${X12_NODE_LIST:-}" ] && nodes="$X12_NODE_LIST"  # explicit choice, e.g. X12_NODE_LIST="c8 c9 c6"
  [ -n "$nodes" ] || nodes=$(printf 'node%d ' $(seq 1 "$X12_NODES"))

  cat > "$CDIR/campaign.txt" <<EOF
run_id      $RUN_ID
mini        $MINI (pilot $PILOT)
commit      $commit
submitted   $(date -Iseconds) by $USER on $(hostname)
NS          $NS
sets        all=$SET_ALL sub20=$SET_SUB20 scaling=$SET_SCALING profile=$SET_PROFILE
X12 nodes   $nodes
EOF

  say "submit"
  local P=$PREFIX BEST="$CDIR/best_configs"
  local base="legacy,paper,cusparse"
  submit X1 gpu "${P}X1" "$M_ALL" "" "$GPU_CAP" "" \
    VARIANTS="$base" NS="$NS" EXTRA="--energy-ms $ENERGY_MS"
  submit X2 gpu "${P}X2" "$M_ALL" "" "$GPU_CAP" "" \
    VARIANTS="paper" NS="$NS" EXTRA="--autotune --ldg-ablation"
  submit BEST single "${P}X2" - "afterany:X2" 1 "-t 00:20:00" \
    STEP_NAME=BEST STEP_DONE="$CDIR/BEST.done" \
    STEP_CMD="$PY scripts/analysis/best_configs.py --exp ${P}X2 --out $BEST"
  submit X4 gpu "${P}X4" "$M_ALL" "afterok:BEST" "$GPU_CAP" "" \
    VARIANTS="legacy2,crc_cf2_rpb8_v1_ldg0_sw0,cusparse" NS="$NS" BEST_DIR="$BEST" \
    EXTRA="--timing warm,cold,graph --energy-ms $ENERGY_MS"
  submit X6 ncu "${P}X6" "$M_PROF" "afterok:BEST" "$NCU_CAP" "" \
    VARIANTS="$base" NS="$NS_NCU" MODE=counters BEST_DIR="$BEST"
  submit X7 cpu "${P}X7" "$M_ALL" "" "$CPU_CAP" "" \
    VARIANTS="default,sched,blocked,simd" NS="$NS" THREADS=16
  submit X8 cpu "${P}X8" "$M_SCAL" "" "$CPU_CAP" "" \
    VARIANTS="default" NS="$NS" THREADS="$CPU_THREADS_SCALING"
  submit X15 gpu "${P}X15" "$M_SMS" "afterok:BEST" "$GPU_CAP" "" \
    VARIANTS="cusparse" NS="128,512" BEST_DIR="$BEST" EXTRA="--sm-counts $SM_COUNTS"
  submit X17 gpu "${P}X17" "$M_SUB" "" "$GPU_CAP" "" \
    VARIANTS="cusparse,paper,selector" NS="$NS" EXTRA="--autotune --precision f16"
  submit X16 gpu "${P}X16" "$M_TRACE" "afterok:BEST" "$GPU_CAP" "" \
    VARIANTS="crc_cf1_rpb4_v1" NS=128 BEST_DIR="$BEST" EXTRA="--trace results/raw/${P}X16"
  if [ -s "$LOCALITY_MANIFEST" ]; then  # vertex order: autotune + references on each relabeling
    local M_LOC="$GESPMM_DATA/manifests/$RUN_ID/locality.txt"
    if [ "$LOCALITY_LINES" -gt 0 ]; then head -"$LOCALITY_LINES" "$LOCALITY_MANIFEST" > "$M_LOC"; else cp "$LOCALITY_MANIFEST" "$M_LOC"; fi
    submit X14 gpu "${P}X14" "$M_LOC" "" "$GPU_CAP" "" \
      VARIANTS="legacy2,cusparse" NS="$NS" EXTRA="--autotune"
  else
    echo "no $LOCALITY_MANIFEST: X14 skipped (run scripts/data/gen_locality.sh first)"
  fi
  local g part dev cap
  for g in $X13_GPUS; do  # cross-generation: X1 variants (warm + cold) and the autotune sweep per GPU
    IFS=: read -r part dev cap <<< "$g"
    submit "X13_$part" gpu "${P}X13_$part" "$M_SUB" "" "$cap" "-p $part" \
      VARIANTS="$base" NS="$NS" DEVICE_NAME="$dev" EXTRA="--timing warm,cold"
    submit "X13a_$part" gpu "${P}X13a_$part" "$M_SUB" "" "$cap" "-p $part" \
      VARIANTS="paper" NS="$NS" DEVICE_NAME="$dev" EXTRA="--autotune"
  done
  local n r=0
  for n in $nodes; do  # the same X1 variants, one replica pinned to each node, after X1
    r=$((r + 1))       # (rows carry the host; resubmit_failed.sh --repin moves a stuck replica)
    submit "X12_r$r" gpu "${P}X12_r$r" "$M_SUB" "afterany:X1" 1 "-w $n" \
      VARIANTS="$base" NS="$NS"
  done

  if [ "$DRY" = 1 ]; then
    echo; column -t -s $'\t' "$CDIR/jobs.tsv"; rm -rf "$CDIR"
    return
  fi
  mkdir -p results/campaign
  echo "$RUN_ID" > "results/campaign/CURRENT$([ "$MINI" = 1 ] && echo _mini)"
  echo
  column -t -s $'\t' "$CDIR/jobs.tsv" | cut -c1-110
  echo
  echo "submitted run $RUN_ID. Check with: bash scripts/status.sh$([ "$PILOT" = 1 ] && echo ' --pilot' || { [ "$MINI" = 1 ] && echo ' --mini'; })"
}

# ------------------------------------------------------------------------------------ phase 2
phase2() {
  RUN_ID=$(current_run)
  CDIR="results/campaign/$RUN_ID"
  local P=$PREFIX  # training reads every ${P}X* experiment: autotune from X2, cuSPARSE from X1/X4
  say "phase 2 of $RUN_ID"
  if ! $PY scripts/analysis/campaign.py complete "$CDIR"; then
    $PY scripts/analysis/campaign.py status "$CDIR" | tail -20
    if [ "$FORCE" = 0 ]; then
      echo "phase 1 is not finished (see above): wait, run resubmit_failed.sh, or pass --force"
      exit 1
    fi
    echo "--force: continuing with what phase 1 has"
  fi
  [ "$DRY" = 1 ] && { echo "[dry-run] would train, build and submit X10 and X11"; return; }

  say "selector, training split only (for the held-out X10 measurement)"
  local ST="$CDIR/sel_train"
  mkdir -p "$ST"
  $PY scripts/analysis/train_selector.py --exp-prefix "${P}X" --model train \
    --header "$ST/selector_generated.hpp" --out "$ST" > "$ST/train.log"
  sed -n '1,14p' "$ST/train.log"
  BUILD_DIR=build-arc-seltrain bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR="$(pwd)/$ST"
  build-arc-seltrain/test_selector
  local M_TEST
  M_TEST=$(manifest "$ST/test_matrices.txt" seltest)
  submit X10 gpu "${P}X10" "$M_TEST" "" "$GPU_CAP" "" \
    VARIANTS="selector" NS="$NS" BUILD=build-arc-seltrain

  say "selector, all matrices (the deployed model)"
  local SA sel_env=()
  if [ "$MINI" = 1 ]; then  # the rehearsal must not replace the committed model
    SA="$CDIR/sel_all"
    mkdir -p "$SA"
    $PY scripts/analysis/train_selector.py --exp-prefix "${P}X" --model all \
      --header "$SA/selector_generated.hpp" --out "$SA" > "$SA/train.log"
    sel_env=(GESPMM_SELECTOR_DIR="$(pwd)/$SA")
  else
    $PY scripts/analysis/train_selector.py --exp-prefix "${P}X" --model all > "$CDIR/train_all.log"
    bash scripts/arc/build.sh
    (cd build-arc && ctest -R selector --output-on-failure | tail -2)
    echo "include/selector_generated.hpp and tests/selector_cases.inc changed: pull them to the Mac"
    echo "(bash scripts/sync_arc.sh --pull) and commit."
  fi
  submit X11 single "${P}X11" - "" 1 "" \
    STEP_NAME=X11 STEP_DONE="$CDIR/X11.done" GRAPHS="$TORCH_GRAPHS" MAX_GRAPHS="$MAX_GRAPHS" "${sel_env[@]}" \
    STEP_CMD="bash scripts/slurm/torch_gcn.sbatch"
  echo
  echo "submitted X10 and X11. Check with: bash scripts/status.sh$([ "$PILOT" = 1 ] && echo ' --pilot' || { [ "$MINI" = 1 ] && echo ' --mini'; })"
}

"$PHASE"
