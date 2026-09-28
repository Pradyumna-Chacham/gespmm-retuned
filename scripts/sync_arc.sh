#!/usr/bin/env bash
# Mac <-> ARC sync (ARC has no GitHub credentials, so code travels by rsync; needs the NCSU VPN).
#   bash scripts/sync_arc.sh           push code + .git to arc:gespmm-retuned (so builds stamp the right commit)
#   bash scripts/sync_arc.sh --pull    pull results/raw and logs back from ARC
# Pushing never touches ARC's results/raw or logs, so a running campaign's output is safe.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${ARC_HOST:-arc}"
if [ "${1:-}" = "--pull" ]; then
  rsync -az --exclude '*.trace' "$HOST:gespmm-retuned/results/raw/" results/raw/   # traces stay on ARC (large)
  rsync -az "$HOST:gespmm-retuned/results/datasets_locality.csv" results/ 2>/dev/null || true
  rsync -az "$HOST:gespmm-retuned/results/best_configs/" results/best_configs/ 2>/dev/null || true
  rsync -az "$HOST:gespmm-retuned/results/campaign/" results/campaign/ 2>/dev/null || true
  echo "pulled results from $HOST"
else
  rsync -az --exclude 'build*/' --exclude .venv --exclude .cache --exclude results/raw --exclude results/campaign \
        --exclude results/best_configs --exclude logs --exclude '__pycache__' ./ "$HOST:gespmm-retuned/"
  echo "pushed $(git rev-parse --short=12 HEAD)$(git diff --quiet HEAD -- . ':!results' ':!docs' || echo -dirty) to $HOST"
fi
