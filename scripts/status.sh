#!/usr/bin/env bash
# Campaign progress (safe to run any time, read-only apart from <campaign>/flagged.csv):
#   bash scripts/status.sh [--mini | --pilot | RUN_ID]
# Per job: finished tasks / manifest size, Slurm tasks running / pending / failed, rows written,
# wrong results, oom / unsupported rows, and flagged rows (warm CV > 5% or a throttling clock
# reason; listed in results/campaign/<run>/flagged.csv). Then your queue.
set -euo pipefail
cd "$(dirname "$0")/.."
MINI=0 PILOT=0
[ "${1:-}" = --mini ] && { MINI=1; shift; }
[ "${1:-}" = --pilot ] && { MINI=1; PILOT=1; shift; }
export MINI PILOT
source scripts/env_arc.sh >/dev/null 2>&1 || true  # conda python (ARC's system python3 is 3.6)
source scripts/campaign.env
source scripts/campaign_lib.sh
RUN_ID="${1:-$(current_run)}"
echo "campaign $RUN_ID  ($(date '+%a %H:%M'))"
python3 scripts/analysis/campaign.py status "results/campaign/$RUN_ID"
echo
squeue -u "$USER" -h -o '%.10i %.22j %.8T %.10M %R' 2>/dev/null | head -25 || true
