#!/usr/bin/env bash
# Re-run whole experiments of the current campaign with the current code, e.g. after a fix:
#   bash scripts/rerun_experiments.sh [--after=X10,X11] [--dry-run] [--mini] X7 X8
# For each name: moves results/raw/<EXP> to results/archive/<run>-rerun-<time>/ (nothing is deleted;
# bench_* would otherwise skip the matrices it already has), then resubmits it with its original
# settings (results/campaign/<run>/env/<NAME>.env), recorded in jobs.tsv like any other submission.
# --after: start only when those campaign jobs have finished (by name, latest submission of each).
# Run it on the login node (it only moves files and calls sbatch) or from a step job.
set -euo pipefail
cd "$(dirname "$0")/.."
AFTER="" DRY=0 MINI=0 names=()
for a in "$@"; do
  case "$a" in
    --after=*) AFTER=${a#--after=} ;;
    --dry-run) DRY=1 ;;
    --mini) MINI=1 ;;
    -*) echo "unknown option $a"; exit 2 ;;
    *) names+=("$a") ;;
  esac
done
[ ${#names[@]} -gt 0 ] || { sed -n '2,8p' "$0"; exit 2; }
export DRY MINI
source scripts/env_arc.sh >/dev/null 2>&1 || true
source scripts/campaign.env
source scripts/campaign_lib.sh
RUN_ID=$(current_run)
CDIR="results/campaign/$RUN_ID"
deps=""
if [ -n "$AFTER" ]; then
  IFS=',' read -ra after <<< "$AFTER"
  for n in "${after[@]}"; do deps="${deps:+$deps,}afterany:$n"; done
fi
dest="results/archive/$RUN_ID-rerun-$(date +%Y%m%d-%H%M)"
for n in "${names[@]}"; do
  envf="$CDIR/env/$n.env"
  [ -f "$envf" ] || { echo "no $envf (not an experiment of $RUN_ID)"; exit 1; }
  exp=$(envval "$envf" EXP)
  if [ -d "results/raw/$exp" ]; then
    if [ "$DRY" = 1 ]; then
      echo "[dry-run] would move results/raw/$exp to $dest/"
    else
      mkdir -p "$dest"
      mv "results/raw/$exp" "$dest/"
    fi
  fi
  echo "$n -> $(submit_env "$n" "$envf" "$deps" "")${deps:+ (after ${AFTER})}"
done
