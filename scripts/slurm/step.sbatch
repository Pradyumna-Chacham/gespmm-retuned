#!/usr/bin/env bash
#SBATCH -J gespmm-step
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o logs/step_%j.out
# One campaign step that isn't a per-matrix array (best-config extraction, the PyTorch benchmark),
# submitted by scripts/run_all.sh so it can sit in the Slurm dependency chain:
#   STEP_NAME   name in jobs.tsv
#   STEP_CMD    command line, run with bash -c from the repo root in the conda env
#   STEP_DONE   file touched when STEP_CMD succeeds (what status.sh / resubmit_failed.sh check)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
echo "step ${STEP_NAME:-?} on $(hostname): $STEP_CMD"
rm -f "$STEP_DONE"
if bash -c "$STEP_CMD"; then
  date -Iseconds > "$STEP_DONE"
  echo "step ${STEP_NAME:-?} done"
else
  rc=$?
  echo "step ${STEP_NAME:-?} FAILED (exit $rc)"
  exit "$rc"
fi
