#!/usr/bin/env bash
# One-command reproduction check (ARC login node, from anywhere; submits Slurm jobs only, no compute here):
#   bash scripts/reproduce/run_check.sh [all|data|gpu|cpu|report]      (default: all)
# all = DATA -> (GPU, CPU in parallel, each afterok:DATA) -> REPORT (afterany on both).
# Environment overrides:
#   GPU_PART (rtx5060ti16g)  CPU_PART (turin)  DATA_PART (normal)
#   GPU_SBATCH / CPU_SBATCH  extra sbatch arguments, e.g. GPU_SBATCH="-x c58"
#   RUN                      output directory (results/reproduce/<timestamp>)
# Steps run on their own reuse an existing RUN, e.g.  RUN=results/reproduce/X bash scripts/reproduce/run_check.sh report
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node (sbatch not found)"; exit 1; }
what="${1:-all}"
case "$what" in all|data|gpu|cpu|report) ;; *) echo "usage: $0 [all|data|gpu|cpu|report]"; exit 2 ;; esac

GPU_PART="${GPU_PART:-rtx5060ti16g}"
CPU_PART="${CPU_PART:-turin}"
DATA_PART="${DATA_PART:-normal}"
RUN="${RUN:-results/reproduce/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RUN" logs
RUN="$(cd "$RUN" && pwd)"   # absolute: the jobs write here from their own working directory
export RUN

submit() {  # submit NAME DEPENDENCY(or empty) then sbatch arguments and script
  local name="$1" dep="$2"; shift 2
  local opt=()
  [ -n "$dep" ] && opt+=(--dependency="$dep")
  local id
  id="$(sbatch --parsable --export=ALL ${opt[@]+"${opt[@]}"} "$@")"
  id="${id%%;*}"
  echo "$name job $id" >&2
  echo "$id"
}

# shellcheck disable=SC2206
gpu_extra=(${GPU_SBATCH:-})
# shellcheck disable=SC2206
cpu_extra=(${CPU_SBATCH:-})

dj="" gj="" cj="" rj=""
case "$what" in
  all)
    dj="$(submit data "" -p "$DATA_PART" scripts/slurm/reproduce_data.sbatch)"
    gj="$(submit gpu "afterok:$dj" -p "$GPU_PART" ${gpu_extra[@]+"${gpu_extra[@]}"} scripts/slurm/reproduce_gpu.sbatch)"
    cj="$(submit cpu "afterok:$dj" -p "$CPU_PART" ${cpu_extra[@]+"${cpu_extra[@]}"} scripts/slurm/reproduce_cpu.sbatch)"
    rj="$(submit report "afterany:$gj:$cj" scripts/slurm/reproduce_report.sbatch)" ;;
  data)   dj="$(submit data "" -p "$DATA_PART" scripts/slurm/reproduce_data.sbatch)" ;;
  gpu)    gj="$(submit gpu "" -p "$GPU_PART" ${gpu_extra[@]+"${gpu_extra[@]}"} scripts/slurm/reproduce_gpu.sbatch)" ;;
  cpu)    cj="$(submit cpu "" -p "$CPU_PART" ${cpu_extra[@]+"${cpu_extra[@]}"} scripts/slurm/reproduce_cpu.sbatch)" ;;
  report) rj="$(submit report "" scripts/slurm/reproduce_report.sbatch)" ;;
esac

echo
echo "run directory: $RUN"
echo "logs:          logs/chk_*_<jobid>.out"
echo "report:        $RUN/REPORT.md (written by the report job when both measurement jobs have ended)"
echo "markers:       $RUN/DONE_data, DONE_gpu, DONE_cpu, DONE_report"
[ "$what" = all ] && echo "status:        squeue -u \$USER"
exit 0
