#!/usr/bin/env bash
# Re-queue whatever the campaign is missing (idempotent: finished matrices are never re-run).
#   bash scripts/resubmit_failed.sh [--mini | --pilot] [--dry-run] [--repin] [RUN_ID]
# For each job in submission order:
#   - still has running/pending tasks -> left alone
#   - array (gpu/cpu/ncu): the manifest entries without output are resubmitted as a new array with
#     the same environment (results/campaign/<run>/env/<job>.env)
#   - single step (BEST, TRAIN, X11 / Y11): resubmitted if it hasn't succeeded, or if a job it depends on was
#     resubmitted in this pass (BEST must see the finished X2)
#   - a job whose dependency was resubmitted in this pass waits for the new submission
# --repin: a node-pinned job (X12 replicas, "-w node") is moved to an idle node that no other
#   pinned job uses (for a replica stuck behind someone else's job: scancel it first).
# A matrix that fails every time (e.g. a crash) keeps showing up here: read its log in logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
MINI=0 PILOT=0 DRY=0 REPIN=0 RUN=""
for a in "$@"; do
  case "$a" in
    --mini) MINI=1 ;;
    --pilot) MINI=1 PILOT=1 ;;
    --dry-run) DRY=1 ;;
    --repin) REPIN=1 ;;
    *) RUN=$a ;;
  esac
done
export MINI PILOT DRY
[ "$DRY" = 1 ] && export DRY_NO_RECORD=1
source scripts/env_arc.sh >/dev/null 2>&1 || true
source scripts/campaign.env
source scripts/campaign_lib.sh
RUN_ID="${RUN:-$(current_run)}"
CDIR="results/campaign/$RUN_ID"
[ -s "$CDIR/jobs.tsv" ] || { echo "no $CDIR/jobs.tsv"; exit 1; }

active() {  # any task of any job id submitted under NAME still queued or running?
  local ids
  ids=$(awk -F'\t' -v n="$1" '$1 == n { printf "%s%s", sep, $2; sep = "," }' "$CDIR/jobs.tsv")
  [ -n "$(squeue -h -j "$ids" -o %i 2>/dev/null)" ]
}

# Nodes whose GPU was unusable in this campaign (scripts/slurm/gpu_check.sh) are excluded from now on.
ids=$(cut -f2 "$CDIR/jobs.tsv" | sort -u | tr '\n' ' ')
AUTO_EXCLUDE=$(for id in $ids; do cat logs/*_"${id}"_*.out logs/*_"${id}".out 2>/dev/null || true; done \
               | sed -n 's/^GPU UNAVAILABLE on \([^:]*\):.*/\1/p' | sort -u | paste -sd, -)
export AUTO_EXCLUDE
[ -n "$AUTO_EXCLUDE" ] && echo "excluding nodes with a broken GPU: $AUTO_EXCLUDE"

declare -A redone=()
names=$(awk -F'\t' '!seen[$1]++ { print $1 }' "$CDIR/jobs.tsv")
n_re=0
for name in $names; do
  envf="$CDIR/env/$name.env"
  kind=$(envval "$envf" CAMPAIGN_KIND)
  deps=$(envval "$envf" CAMPAIGN_DEPS)
  # dependencies only matter if the upstream job was resubmitted just now
  newdeps=""
  IFS=',' read -ra parts <<< "$deps"
  for p in "${parts[@]}"; do
    [ -n "$p" ] && [ -n "${redone[${p#*:}]:-}" ] && newdeps="${newdeps:+$newdeps,}$p"
  done
  if active "$name"; then
    echo "$name: still queued/running, left alone"
    continue
  fi
  if [ "$kind" = single ]; then
    if [ -e "$CDIR/$name.done" ] && [ -z "$newdeps" ]; then continue; fi
    rm -f "$CDIR/$name.done"
    id=$(submit_env "$name" "$envf" "$newdeps" "")
    echo "$name: resubmitted as $id${newdeps:+ (after $newdeps)}"
  else
    spec=$(python3 scripts/analysis/campaign.py missing "$CDIR" "$name")
    [ -n "$spec" ] || continue
    sb=$(envval "$envf" CAMPAIGN_SBATCH)
    if [ "$REPIN" = 1 ] && [[ "$sb" == *"-w "* ]]; then
      used=$(cat "$CDIR"/env/*.env | sed -n "s/.*CAMPAIGN_SBATCH='-w \([^' ]*\).*/\1/p" | sort -u)
      new=$(sinfo -h -p "$PARTITION" -N -o '%N %t' | awk '$2 ~ /idle|plnd|mix/ {print $1}' | grep -vxF "$used" | head -1)
      if [ -n "$new" ]; then
        sed -i "s/CAMPAIGN_SBATCH='-w [^' ]*/CAMPAIGN_SBATCH='-w $new/" "$envf"
        echo "$name: repinned from ${sb#-w } to $new"
      else
        echo "$name: no free node to repin to, keeping ${sb#-w }"
      fi
    fi
    id=$(submit_env "$name" "$envf" "$newdeps" "$spec")
    echo "$name: resubmitted $(tr ',' '\n' <<< "$spec" | wc -l | tr -d ' ') tasks as $id${newdeps:+ (after $newdeps)}"
  fi
  redone[$name]=1
  n_re=$((n_re + 1))
done
echo "$n_re job(s) resubmitted for $RUN_ID"
