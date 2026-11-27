#!/usr/bin/env bash
# CPU part, phase P0 (docs/review/CPU.md): the baseline jobs that need no new kernels. Run on the ARC login node from
# ~/gespmm-retuned after `bash scripts/sync_arc.sh`. Submits only. Every job runs on the EPYC 9115 nodes of the
# 4060 Ti partition (c0-c3, c54-c56), never on the 5060 Ti hosts, which the GPU final campaign (H2 / H3) uses.
#   bash scripts/sprint/cpu_p0.sh build            CPUBUILD: build-cpu (bench_cpu, test_cpu) + test_cpu
#   bash scripts/sprint/cpu_p0.sh stream           node check: STREAM on each of the 7 nodes -> results/raw/STREAM_<node>
#   [DEP=id] bash ... c1                           C1: MKL_VERBOSE + FP-width counters (cpu_c1.sbatch), and mkl timings
#                                                  on the profile set with MKL_ENABLE_INSTRUCTIONS unset / AVX512 / AVX2
#   [DEP=id] bash ... c4                           C4 + C11: strong scaling (scaling set, threads 1-16) with close and
#                                                  spread binding, same build and nodes; perf cycles,task-clock per task
#   bash ... all                                   build, then stream, c1 and c4 (c1 / c4 after the build)
# DEP adds --dependency=afterok:DEP (ARC ignores SBATCH_DEPENDENCY).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
NODES=(-p turin -x "c[4-10,27,29,50-53,58-59]")   # turin minus the 5060 Ti and RTX PRO 6000 hosts = c0-c3, c54-c56
B=build-cpu
MD="$HOME/gespmm-data/manifests/nov2026"
NS="16,32,64,128,256,512"
opt=()
[ -n "${DEP:-}" ] && opt+=(--dependency="afterok:$DEP")
arr() {  # arr EXP MANIFEST CONC TIME VARIANTS THREADS [VAR=value ...]: cpu_array.sbatch over a manifest
  local e=$1 m=$2 c=$3 t=$4 v=$5 th=$6 n j; shift 6
  n=$(wc -l < "$m")
  j=$(env "$@" EXP="$e" MANIFEST="$m" BUILD=$B VARIANTS="$v" NS="$NS" THREADS="$th" \
      sbatch --parsable --export=ALL "${opt[@]}" "${NODES[@]}" -t "$t" --array="0-$((n - 1))%$c" -J "gespmm-$e" \
      scripts/slurm/cpu_array.sbatch)
  echo "$e ${j%%;*}"
}
build() {
  local j
  j=$(sbatch --parsable "${NODES[@]}" -N 1 --exclusive -t 00:40:00 -J gespmm-CPUBUILD -o logs/cpubuild_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 | grep -E \"MKL|Error\" || true
cmake --build $B -j 16 --target bench_cpu test_cpu
$B/test_cpu
echo \"built $B at \$(git rev-parse --short HEAD) on \$(hostname)\"")
  echo "${j%%;*}"
}
stream() {
  local node j
  for node in c0 c1 c2 c3 c54 c55 c56; do
    j=$(OUT="results/raw/STREAM_$node" sbatch --parsable --export=ALL -p turin --nodelist="$node" \
        -J "gespmm-stream-$node" scripts/slurm/stream.sbatch)
    echo "STREAM_$node ${j%%;*}"
  done
}
c1() {
  local j
  j=$(BUILD=$B sbatch --parsable --export=ALL "${opt[@]}" "${NODES[@]}" scripts/slurm/cpu_c1.sbatch)
  echo "C1 ${j%%;*}"
  arr C1t_def "$MD/profile.txt" 3 01:00:00 mkl 16 -u MKL_ENABLE_INSTRUCTIONS
  arr C1t_512 "$MD/profile.txt" 3 01:00:00 mkl 16 MKL_ENABLE_INSTRUCTIONS=AVX512
  arr C1t_avx2 "$MD/profile.txt" 3 01:00:00 mkl 16 MKL_ENABLE_INSTRUCTIONS=AVX2
}
c4() {
  arr C4c "$MD/scaling.txt" 3 06:00:00 default 1,2,4,8,12,16 BIND=close PERF_FREQ=1
  arr C4s "$MD/scaling.txt" 3 06:00:00 default 1,2,4,8,12,16 BIND=spread PERF_FREQ=1
}
case "${1:-}" in
  build) echo "CPUBUILD $(build)" ;;
  stream) stream ;;
  c1) c1 ;;
  c4) c4 ;;
  all)
    b=$(build); echo "CPUBUILD $b"
    stream
    opt=(--dependency="afterok:$b")
    c1; c4 ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
