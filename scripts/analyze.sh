#!/usr/bin/env bash
# One command for the whole analysis (break-day step: `bash scripts/analyze.sh`).
#   bash scripts/analyze.sh [--exp-prefix X] [--out DIR]    extra args go to analyze.py
# Uses the ARC conda env when present, else the repo's .venv (local development).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f scripts/env_arc.sh ] && [ -d "$HOME/miniforge3/envs/gespmm" ]; then
  source scripts/env_arc.sh >/dev/null 2>&1
  PY=python
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
else
  echo "no Python env: run scripts/arc/setup_miniforge.sh (ARC) or create .venv (local)"; exit 1
fi
MPLBACKEND=Agg "$PY" scripts/analysis/analyze.py "$@"
echo "open results/analysis/SUMMARY.md"
