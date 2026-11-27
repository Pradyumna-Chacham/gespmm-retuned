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
#   [DEP=id] bash ... c3                           C3: MKL option labels (VARIANTS=mklopts) on the profile set, all six N,
#                                                  16 threads; C3 = close binding, C3s = spread binding
#   bash ... aocl-build                            one --exclusive job: scripts/arc/build_aocl.sh (AOCL-Sparse + deps from
#                                                  source into ~/aocl/<version>), then rebuild build-cpu + test_cpu;
#                                                  prints the job id (use it as DEP for c2)
#   [DEP=aocl-build id] bash ... c2                C2: aocl and mkl on the profile set, all six N, 16 threads
#   [DEP=id] bash ... p1                           P1: cpu_perf.sbatch with Zen counters (EVENTS=zen), perf record, MKL_VERBOSE
#                                                  and RAPL on mkl, mkl+col and our kernels (+ aocl when built) -> results/raw/P1
# BUILD_DIR=<dir> (default build-cpu) for every mode: build into / run from that tree.
# DEP adds --dependency=afterok:DEP (ARC ignores SBATCH_DEPENDENCY).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
NODES=(-p turin -x "c[4-10,27,29,50-53,58-59]")   # turin minus the 5060 Ti and RTX PRO 6000 hosts = c0-c3, c54-c56
B="${BUILD_DIR:-build-cpu}"   # BUILD_DIR: a separate tree per round, so running arrays keep their binary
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
build() {  # build [PRE_COMMAND [TIME [NAME]]]: PRE_COMMAND runs first inside the job (aocl-build: the AOCL source build)
  local j pre=${1:-true} t=${2:-00:40:00} nm=${3:-CPUBUILD}
  j=$(sbatch --parsable "${opt[@]}" "${NODES[@]}" -N 1 --exclusive -t "$t" -J "gespmm-$nm" -o "logs/${nm,,}_%j.out" --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
$pre
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 | grep -E \"MKL|AOCL|Error\" || true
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
c3() {
  arr C3 "$MD/profile.txt" 3 01:00:00 mklopts 16 BIND=close
  arr C3s "$MD/profile.txt" 3 01:00:00 mklopts 16 BIND=spread
}
c2() {
  arr C2 "$MD/profile.txt" 3 01:00:00 aocl,mkl 16
}
p1() {
  local j
  j=$(env BUILD=$B SKIP_BUILD=1 EVENTS=zen RECORD=1 VERBOSE=1 RAPL=1 OUTDIR=results/raw/P1 EXP=P1 \
      VARIANTS="mkl mkl+col omp:dynamic:64 merge omp:dynamic:64+pk0 omp:dynamic:64@256 aocl" \
      sbatch --parsable --export=ALL "${opt[@]}" "${NODES[@]}" -t 03:00:00 -J gespmm-P1 scripts/slurm/cpu_perf.sbatch)
  echo "P1 ${j%%;*}"   # aocl is skipped by the script (bench_cpu rejects it) when the binary has no AOCL
}
case "${1:-}" in
  build) echo "CPUBUILD $(build)" ;;
  stream) stream ;;
  c1) c1 ;;
  c4) c4 ;;
  c3) c3 ;;
  c2) c2 ;;
  p1) p1 ;;
  aocl-build) echo "AOCLBUILD $(build "bash scripts/arc/build_aocl.sh" 01:00:00 AOCLBUILD)" ;;
  all)
    b=$(build); echo "CPUBUILD $b"
    stream
    opt=(--dependency="afterok:$b")
    c1; c4 ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac
