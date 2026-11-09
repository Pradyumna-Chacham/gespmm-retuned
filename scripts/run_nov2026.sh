#!/usr/bin/env bash
# Campaign nov2026 (docs/PHASE3_IMPLEMENTATION.md section 8) from the ARC login node. Nothing heavy runs
# on the login node: the build, the tests, the training and the data generation are Slurm jobs.
#
#   bash scripts/run_nov2026.sh data   [--dry-run]                      the 12 CoV 8 / 16 grid matrices + re-index
#   bash scripts/run_nov2026.sh phase1 [--mini] [--dry-run] [--allow-dirty]
#   bash scripts/run_nov2026.sh phase2 [--mini] [--dry-run] [--force]
#   bash scripts/run_nov2026.sh phase3 [--mini] [--dry-run] [--force]
#   bash scripts/status.sh [--mini]            progress, failures, flagged rows
#   bash scripts/resubmit_failed.sh [--mini]   re-queue what's missing (idempotent)
#   bash scripts/analyze.sh --exp-prefix Y     figures, tables, SUMMARY.md
#
# data:   sbatch scripts/slurm/gen_synth.sbatch (not bookkept: its id is printed). When it is done, sync datasets.csv.
# phase1: submits (Slurm dependencies in []), ids ${PREFIX}Y*:
#   BUILD  scripts/arc/build.sh + ctest -LE "gpu|cpu" as a step on the GPU partition
#   Y2     paper,cusparse,selector,rulebook,auto + autotune + --merge-top 3 --bin-top 3        nov_all [BUILD]
#   BEST   best_configs.py --decomps row,merge,bin from Y2                                   [afterany Y2]
#   Y6     Nsight Compute counters: paper, cusparse + BEST (row / merge / bin)       profile [BEST]
#   Y16    warp traces: crc_cf1_rpb4_v1 + BEST                                         trace6 [BEST]
#   Y7     CPU: default (incl. merge), sched, blocked, simd; 16 threads                nov_all [BUILD]
#   Y8     CPU strong scaling, threads 1..16                                         scaling12 [BUILD]
# phase2 (needs phase 1 complete, or --force): the TRAIN step (scripts/slurm/nov_train.sh): kNN + rulebook
#   trained on the Y2 training split into <campaign dir>/sel_train and built into build-arc-seltrain; then on all
#   matrices into include/ + tests/ and build-arc rebuilt (--mini: into <campaign dir>/sel_all instead).
# phase3 (needs TRAIN done, or --force): Y10 selector,rulebook,auto on the held-out matrices with
#   build-arc-seltrain; Y11 PyTorch GCN with the deployed headers (ours_auto among the backends).
#
# --mini: the dress rehearsal (scripts/campaign.env: 5 small matrices, 3 widths, ids mini_Y*, own run id).
# --dry-run prints the sbatch lines without submitting. Settings: scripts/campaign.env (CAMPAIGN=nov2026).
# Bookkeeping: results/campaign/<run id>/ (campaign_lib.sh); results/campaign/CURRENT[_mini] names the run.
set -euo pipefail
cd "$(dirname "$0")/.."

PHASE="${1:-}"
case "$PHASE" in data|phase1|phase2|phase3) ;; *) sed -n '2,29p' "$0"; exit 2 ;; esac
shift
MINI=0 PILOT=0 DRY=0 ALLOW_DIRTY=0 FORCE=0
for a in "$@"; do
  case "$a" in
    --mini) MINI=1 ;;
    --dry-run) DRY=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
export MINI PILOT DRY CAMPAIGN=nov2026
_data="${GESPMM_DATA:-}"  # (env_arc.sh sets it; an explicit GESPMM_DATA wins, e.g. for a dry run elsewhere)
set +eu; source scripts/env_arc.sh >/dev/null 2>&1; set -eu
[ -z "$_data" ] || export GESPMM_DATA="$_data"
source scripts/campaign.env
source scripts/campaign_lib.sh
submit() { submit_job "$@" > /dev/null; }  # ids go to jobs.tsv, printed as a table at the end
PY=python3
command -v sbatch >/dev/null || [ "$DRY" = 1 ] || { echo "no sbatch here: run this on the ARC login node"; exit 1; }
say() { printf '\n== %s\n' "$*"; }

manifest() {  # manifest SETFILE NAME -> path of the resolved manifest (file checks only: cheap on the login node)
  local out="$GESPMM_DATA/manifests/$RUN_ID/$2.txt"
  GESPMM_DATA="$GESPMM_DATA" bash scripts/profile/make_manifest.sh "$1" "$out" >&2 || { echo "manifest $2 incomplete" >&2; return 1; }
  echo "$out"
}

status_flag() { [ "$PILOT" = 1 ] && echo ' --pilot' || { [ "$MINI" = 1 ] && echo ' --mini'; } || true; }

# ------------------------------------------------------------------------------------ data
data() {
  if [ "$MINI" = 1 ]; then echo "data: no --mini (the rehearsal uses the existing mini sets)"; exit 2; fi
  [ "$DRY" = 1 ] && { echo "[dry-run] data: sbatch scripts/slurm/gen_synth.sbatch"; return; }
  mkdir -p logs
  local id
  id=$(sbatch --parsable scripts/slurm/gen_synth.sbatch)
  echo "submitted gen_synth as job ${id%%;*} (log gen_synth_${id%%;*}.out). When it is done: sync datasets.csv"
  echo "(bash scripts/sync_arc.sh --pull), then: bash scripts/run_nov2026.sh phase1 --mini"
}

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
    old=$(ls -d results/raw/mini_Y* 2>/dev/null || true)
    if [ -n "$old" ]; then
      mkdir -p "results/archive/$prev"
      mv $old "results/archive/$prev/"
      echo "archived the previous rehearsal's outputs to results/archive/$prev/"
    fi
  fi

  say "binary commit ($RUN_ID)"
  local commit  # (the build itself is the BUILD step; the tree it builds is the one on disk now)
  commit=$(git describe --always --dirty 2>/dev/null || echo unknown)
  echo "commit: $commit"
  if [[ "$commit" == *-dirty || "$commit" == unknown ]] && [ "$MINI" = 0 ] && [ "$ALLOW_DIRTY" = 0 ] && [ "$DRY" = 0 ]; then
    echo "refusing to start the real campaign from uncommitted code (commit '$commit'): commit + sync first, or --allow-dirty"
    exit 1
  fi

  say "manifests"
  local M_ALL M_SCAL M_PROF M_TRACE
  M_ALL=$(manifest "$SET_ALL" all)
  M_SCAL=$(manifest "$SET_SCALING" scaling)
  M_PROF=$(manifest "$SET_PROFILE" profile)
  M_TRACE=$(manifest "$SET_TRACE" trace)

  cat > "$CDIR/campaign.txt" <<EOT
run_id      $RUN_ID
campaign    nov2026
mini        $MINI
commit      $commit
submitted   $(date -Iseconds) by $USER on $(hostname)
NS          $NS
sets        all=$SET_ALL scaling=$SET_SCALING profile=$SET_PROFILE trace=$SET_TRACE
EOT

  say "submit"
  local P=$PREFIX BEST="$CDIR/best_configs"
  submit BUILD single "${P}Y2" - "" 1 "-t 00:30:00" \
    STEP_NAME=BUILD STEP_DONE="$CDIR/BUILD.done" \
    STEP_CMD='bash scripts/arc/build.sh && (cd build-arc && ctest -LE "gpu|cpu" --output-on-failure)'
  submit Y2 gpu "${P}Y2" "$M_ALL" "afterok:BUILD" "$GPU_CAP" "" \
    VARIANTS="paper,cusparse,selector,rulebook,auto" NS="$NS" EXTRA="--autotune --merge-top 3 --bin-top 3"
  submit BEST single "${P}Y2" - "afterany:Y2" 1 "-t 00:20:00" \
    STEP_NAME=BEST STEP_DONE="$CDIR/BEST.done" \
    STEP_CMD="$PY scripts/analysis/best_configs.py --exp ${P}Y2 --decomps row,merge,bin --out $BEST"
  submit Y6 ncu "${P}Y6" "$M_PROF" "afterok:BEST" "$NCU_CAP" "" \
    VARIANTS="paper,cusparse" NS="$NS_NCU" MODE=counters BEST_DIR="$BEST"
  submit Y16 gpu "${P}Y16" "$M_TRACE" "afterok:BEST" "$GPU_CAP" "" \
    VARIANTS="crc_cf1_rpb4_v1" NS="$NS_NCU" BEST_DIR="$BEST" EXTRA="--trace results/raw/${P}Y16"
  submit Y7 cpu "${P}Y7" "$M_ALL" "afterok:BUILD" "$CPU_CAP" "" \
    VARIANTS="default,sched,blocked,simd" NS="$NS" THREADS=16
  submit Y8 cpu "${P}Y8" "$M_SCAL" "afterok:BUILD" "$CPU_CAP" "" \
    VARIANTS="default" NS="$NS" THREADS="$CPU_THREADS_SCALING"

  if [ "$DRY" = 1 ]; then
    echo; column -t -s $'\t' "$CDIR/jobs.tsv"; rm -rf "$CDIR"
    return
  fi
  mkdir -p results/campaign
  echo "$RUN_ID" > "results/campaign/CURRENT$([ "$MINI" = 1 ] && echo _mini)"
  echo
  column -t -s $'\t' "$CDIR/jobs.tsv" | cut -c1-110
  echo
  echo "submitted run $RUN_ID. Check with: bash scripts/status.sh$(status_flag)"
}

# ------------------------------------------------------------------------------------ phase 2
phase2() {
  local P=$PREFIX
  if [ "$DRY" = 1 ]; then
    RUN_ID=$(current_run 2>/dev/null || echo "$RUN_ID")
    CDIR=$(mktemp -d)  # throw-away: the env files of a dry run
    touch "$CDIR/jobs.tsv"
  else
    RUN_ID=$(current_run)
    CDIR="results/campaign/$RUN_ID"
  fi
  say "phase 2 of $RUN_ID"
  if [ "$DRY" = 0 ] && [ -n "$(jobid_of TRAIN)" ]; then
    echo "TRAIN was already submitted (job $(jobid_of TRAIN)): use scripts/status.sh and scripts/resubmit_failed.sh"
    exit 1
  fi
  if [ "$DRY" = 0 ] && ! $PY scripts/analysis/campaign.py complete "$CDIR"; then
    $PY scripts/analysis/campaign.py status "$CDIR" | tail -20
    if [ "$FORCE" = 0 ]; then
      echo "phase 1 is not finished (see above): wait, run resubmit_failed.sh, or pass --force"
      exit 1
    fi
    echo "--force: continuing with what phase 1 has"
  fi
  # (training reads every ${P}Y* experiment: autotune and merge cells from Y2)
  submit TRAIN single "${P}Y2" - "" 1 "-t 01:00:00" \
    STEP_NAME=TRAIN STEP_DONE="$CDIR/TRAIN.done" P="$P" CDIR="$CDIR" MINI="$MINI" \
    STEP_CMD="bash scripts/slurm/nov_train.sh"
  if [ "$DRY" = 1 ]; then rm -rf "$CDIR"; return; fi
  echo
  echo "submitted TRAIN. When it is done (bash scripts/status.sh$(status_flag)): bash scripts/run_nov2026.sh phase3$([ "$MINI" = 1 ] && echo ' --mini')"
  [ "$MINI" = 1 ] || echo "then pull include/ + tests/ (bash scripts/sync_arc.sh --pull) and commit the retrained headers."
}

# ------------------------------------------------------------------------------------ phase 3
phase3() {
  local P=$PREFIX ST SA M_TEST sel_env=()
  if [ "$DRY" = 1 ]; then
    RUN_ID=$(current_run 2>/dev/null || echo "$RUN_ID")
    CDIR=$(mktemp -d)
    touch "$CDIR/jobs.tsv"
    ST="results/campaign/$RUN_ID/sel_train"
  else
    RUN_ID=$(current_run)
    CDIR="results/campaign/$RUN_ID"
    ST="$CDIR/sel_train"
    if [ ! -e "$CDIR/TRAIN.done" ]; then
      echo "TRAIN has not finished ($CDIR/TRAIN.done missing): wait, run resubmit_failed.sh, or pass --force"
      [ "$FORCE" = 1 ] || exit 1
      echo "--force: continuing"
    fi
  fi
  say "phase 3 of $RUN_ID"
  if [ "$DRY" = 0 ] && [ -n "$(jobid_of Y10)" ]; then
    echo "Y10 was already submitted (job $(jobid_of Y10)): use scripts/status.sh and scripts/resubmit_failed.sh"
    exit 1
  fi
  if [ -s "$ST/test_matrices.txt" ]; then
    M_TEST=$(manifest "$ST/test_matrices.txt" seltest)
    submit Y10 gpu "${P}Y10" "$M_TEST" "" "$GPU_CAP" "" \
      VARIANTS="selector,rulebook,auto" NS="$NS" BUILD=build-arc-seltrain
  elif [ "$DRY" = 1 ]; then
    echo "[dry-run] no $ST/test_matrices.txt yet: Y10 would use it as the manifest (BUILD=build-arc-seltrain)"
  else
    echo "no $ST/test_matrices.txt"; exit 1
  fi
  if [ "$MINI" = 1 ]; then  # the rehearsal's deployed models stay in the campaign dir
    SA="results/campaign/$RUN_ID/sel_all"
    sel_env=(GESPMM_SELECTOR_DIR="$(pwd)/$SA")
  fi
  submit Y11 single "${P}Y11" - "" 1 "" \
    STEP_NAME=Y11 STEP_DONE="$CDIR/Y11.done" GRAPHS="$TORCH_GRAPHS" MAX_GRAPHS="$MAX_GRAPHS" "${sel_env[@]}" \
    STEP_CMD="bash scripts/slurm/torch_gcn.sbatch"
  if [ "$DRY" = 1 ]; then rm -rf "$CDIR"; return; fi
  echo
  echo "submitted Y10 and Y11. Check with: bash scripts/status.sh$(status_flag)"
}

"$PHASE"
