#!/usr/bin/env bash
# Performance-regression gate (E4): bench_gpu variants auto + cusparse on 6 matrices x N = 16 / 128 / 512 on the
# rtx5060ti16g partition, then a comparison with results/perf_baseline/perf_baseline.csv. Fails (non-zero exit of
# the compare job / of --compare-only) if the geomean of auto time regresses more than 3 % or any (matrix, N)
# more than 10 %.
#   bash scripts/perf_gate.sh                       submit: GPU array (6 tasks) + dependent compare job (login node: submit only)
#   bash scripts/perf_gate.sh --make-baseline       same, but the dependent job writes the baseline instead of comparing
#   bash scripts/perf_gate.sh --compare-only DIR [--make-baseline]
#                                                   compare (or baseline) an existing results directory of gpu_*.csv; no Slurm
# Environment: BUILD (build dir with bench_gpu, default build-arc), GESPMM_DATA (default ~/gespmm-data), TAG (run
# id suffix, default a timestamp), GEOMEAN_LIMIT / CELL_LIMIT (1.03 / 1.10), BASELINE (default
# results/perf_baseline/perf_baseline.csv). Results: results/raw/PG_<TAG>/, report results/raw/PG_<TAG>/report.txt.
# Matrices (profile set, scripts/profile/profile_set.txt): ER regular, dense skewed grid, sparse uniform grid,
# web graph, road network, social graph with extreme skew.
set -euo pipefail
cd "$(dirname "$0")/.."
MATRICES=(synth/paper_er_m16_d10 synth/grid_d128_cov4 synth/grid_d8_cov0 snap/web-Google snap/roadNet-CA snap/wiki-Talk)
NS="16,128,512"
VARIANTS="auto,cusparse"
BASELINE="${BASELINE:-results/perf_baseline/perf_baseline.csv}"
GEOMEAN_LIMIT="${GEOMEAN_LIMIT:-1.03}"
CELL_LIMIT="${CELL_LIMIT:-1.10}"
MAKE=0
COMPARE_ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --make-baseline) MAKE=1 ;;
    --compare-only) shift; COMPARE_ONLY="${1:?--compare-only needs a results directory}" ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "perf_gate: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

compare() {  # compare DIR
  local mk=()
  [ "$MAKE" = 1 ] && mk=(--make-baseline)
  python3 scripts/perf_gate_compare.py --run "$1" --baseline "$BASELINE" --geomean-limit "$GEOMEAN_LIMIT" \
    --cell-limit "$CELL_LIMIT" --report "$1/report.txt" ${mk[@]+"${mk[@]}"}
}

if [ -n "$COMPARE_ONLY" ]; then
  compare "$COMPARE_ONLY"
  exit $?
fi

command -v sbatch >/dev/null || { echo "perf_gate: sbatch not found; run on the ARC login node (or use --compare-only)" >&2; exit 1; }
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
BUILD="${BUILD:-build-arc}"
[ -x "$BUILD/bench_gpu" ] || { echo "perf_gate: $BUILD/bench_gpu missing; build first (scripts/arc/build.sh)" >&2; exit 1; }
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
EXP="PG_$TAG"
mkdir -p logs "results/raw/$EXP"
MAN="$DATA/manifest_perf_gate.txt"
: > "$MAN"
for m in "${MATRICES[@]}"; do
  [ -s "$DATA/$m.csrbin" ] || { echo "perf_gate: missing $DATA/$m.csrbin" >&2; exit 1; }
  echo "$DATA/$m.csrbin" >> "$MAN"
done
[ "$MAKE" = 0 ] && [ ! -s "$BASELINE" ] && { echo "perf_gate: no baseline $BASELINE; run with --make-baseline first" >&2; exit 1; }

arr=$(EXP="$EXP" MANIFEST="$MAN" BUILD="$BUILD" VARIANTS="$VARIANTS" NS="$NS" \
      sbatch --parsable --export=ALL -p rtx5060ti16g -J gespmm-pgate --array=0-$((${#MATRICES[@]} - 1)) \
      scripts/slurm/gpu_array.sbatch)
arr="${arr%%;*}"
flags=""
[ "$MAKE" = 1 ] && flags="--make-baseline"
# afterok: a failed GPU task leaves the gate job pending (never satisfied) instead of passing on partial data;
# ARC ignores SBATCH_DEPENDENCY, so the dependency is passed explicitly.
cmp=$(BASELINE="$BASELINE" GEOMEAN_LIMIT="$GEOMEAN_LIMIT" CELL_LIMIT="$CELL_LIMIT" \
      sbatch --parsable --export=ALL -p rtx5060ti16g -N 1 -t 00:10:00 -J gespmm-pgate-cmp -o "logs/perf_gate_%j.out" \
      --dependency="afterok:$arr" \
      --wrap "cd $PWD && source scripts/env_arc.sh >/dev/null 2>&1; bash scripts/perf_gate.sh --compare-only results/raw/$EXP $flags")
echo "perf_gate: array $arr -> compare job ${cmp%%;*}; results in results/raw/$EXP, log logs/perf_gate_${cmp%%;*}.out"
echo "perf_gate: the compare job exits non-zero on a regression (check: sacct -j ${cmp%%;*} -o JobID,State,ExitCode)"
