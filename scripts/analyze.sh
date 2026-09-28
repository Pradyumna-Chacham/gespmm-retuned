#!/usr/bin/env bash
# One command for the whole analysis (break-day step: `bash scripts/analyze.sh`).
#   bash scripts/analyze.sh [--exp-prefix X] [--out DIR]    extra args go to analyze.py
# Default: the campaign's experiments (ids X1, X2, ...), so pilot_* and mini_* rows stay out.
#   bash scripts/analyze.sh --exp-prefix pilot_              the pilot
#   bash scripts/analyze.sh --exp-prefix mini_ --out results/analysis_mini   the dress rehearsal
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
args=("$@")
[[ " $* " == *" --exp-prefix "* ]] || args+=(--exp-prefix X)
out=results/analysis
for ((i = 0; i < ${#args[@]}; i++)); do [ "${args[i]}" = --out ] && out=${args[i + 1]}; done
MPLBACKEND=Agg "$PY" scripts/analysis/analyze.py "${args[@]}"
echo "open $out/SUMMARY.md"
