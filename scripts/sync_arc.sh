#!/usr/bin/env bash
# Mac <-> ARC sync (ARC has no GitHub credentials, so code travels by rsync; needs the NCSU VPN).
#   bash scripts/sync_arc.sh           push code + .git to arc:gespmm-retuned (so builds stamp the right commit)
#   ARC_DIR=gespmm-gpu bash scripts/sync_arc.sh    use another ARC checkout (parallel sessions must not share one)
#   bash scripts/sync_arc.sh --pull    pull results back from ARC, plus what phase 2 writes into the
#                                      tree (the trained selector header, its test cases, its report)
#                                      and analyze.sh's figures and tables (results/analysis)
# Pushing never touches ARC's results/raw or logs, so a running campaign's output is safe. It refuses
# to run while ARC has a tracked file that differs from the Mac's copy (e.g. a freshly trained selector
# not pulled yet), so a push can't overwrite it.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${ARC_HOST:-arc}"
DIR="${ARC_DIR:-gespmm-retuned}"   # ARC checkout; one per parallel session (e.g. ARC_DIR=gespmm-gpu)
if [ "${1:-}" = "--pull" ]; then
  rsync -az --exclude '*.trace' "$HOST:$DIR/results/raw/" results/raw/   # traces stay on ARC (large)
  rsync -az "$HOST:$DIR/results/datasets_locality.csv" results/ 2>/dev/null || true
  rsync -az "$HOST:$DIR/results/best_configs/" results/best_configs/ 2>/dev/null || true
  rsync -az "$HOST:$DIR/results/campaign/" results/campaign/ 2>/dev/null || true
  # phase 2 (run_all.sh phase2) writes these into the source tree on ARC: commit them after pulling
  rsync -az "$HOST:$DIR/include/"{selector,rulebook}_generated.hpp include/
  rsync -az "$HOST:$DIR/tests/"{selector,rulebook}_cases.inc tests/
  rsync -az "$HOST:$DIR/results/analysis/" results/analysis/ 2>/dev/null || true   # analyze.sh output (incl. selector/)
  echo "pulled results from $HOST"
  git status --short include tests results/analysis/selector | sed 's/^/changed (commit these): /'
else
  changed=$(ssh "$HOST" "cd $DIR && git status --porcelain --untracked-files=no | cut -c4- | xargs -r md5sum" 2>/dev/null || true)
  stale=$(printf '%s\n' "$changed" | while read -r sum f; do
            [ -n "$f" ] || continue
            [ -f "$f" ] && [ "$(md5 -q "$f" 2>/dev/null || md5sum "$f" | cut -d' ' -f1)" = "$sum" ] || echo "$f"
          done)
  if [ -n "$stale" ]; then
    echo "not pushing: ARC has changes the Mac doesn't (pull them first with --pull, then commit):"
    echo "$stale" | sed 's/^/  /'
    exit 1
  fi
  rsync -az --exclude 'build*/' --exclude dist --exclude report/paper --exclude .venv --exclude .cache --exclude results/raw --exclude results/campaign --exclude results/archive --exclude results/reproduce \
        --exclude results/best_configs --exclude logs --exclude '__pycache__' ./ "$HOST:$DIR/"
  echo "pushed $(git rev-parse --short=12 HEAD)$(git diff --quiet HEAD -- . ':!results' ':!docs' || echo -dirty) to $HOST"
fi
