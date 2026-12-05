#!/usr/bin/env bash
#SBATCH -J gespmm-chk-report
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -t 00:10:00
#SBATCH -o logs/chk_report_%j.out
# Reproduction check, step 3: compare the measurements in $RUN with ours and write $RUN/REPORT.md.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${RUN:?RUN must be set (use scripts/reproduce/run_check.sh)}"
set +eu; source scripts/env_arc.sh >/dev/null 2>&1; set -eu
python scripts/reproduce/compare.py "$RUN"
touch "$RUN/DONE_report"
