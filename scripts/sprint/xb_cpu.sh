#!/usr/bin/env bash
# XB (D-221, test B, docs/review/EXPLAINER_TESTS.md): the CPU headline on other CPUs, from the CPU freeze clone
# ~/gespmm-cpufinal at v2.0-cpu (the code behind CF1..CF3). Run on the ARC login node; submits only (no compute here).
#   bash scripts/sprint/xb_cpu.sh            both CPUs: Intel skylake (CFX_skx) and AMD siena (CFX_siena)
#   ONLY=skx|siena bash scripts/sprint/xb_cpu.sh
# Per CPU: one exclusive build job on that partition (new build dir build-cpu-<skx|siena>, march=native, test_cpu run,
# lscpu model and the flags avx512f / avx512_bf16 printed), then the clone's own cpu_array.sbatch, one matrix per
# array task, afterok on the build. Skylake builds with AOCL off (our AOCL is compiled for znver4) and runs the default
# variants (ours + MKL); siena runs default,aocl. Build logs: ~/gespmm-cpufinal/logs/xb_build_<cpu>_<jobid>.out.
# Results: ~/gespmm-cpufinal/results/raw/CFX_skx and CFX_siena; pull them to results/raw/ for xb_analysis.py.
set -euo pipefail
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
CLONE="$HOME/gespmm-cpufinal"
TAG="${TAG:-v2.0-cpu}"
MANIFEST="$HOME/gespmm-data/manifests/nov2026/all.txt"
NS="16,32,64,128,256,512"
ONLY="${ONLY:-all}"
[ -d "$CLONE" ] || { echo "$CLONE missing (run: bash scripts/sprint/cpu_final.sh clone)"; exit 1; }
[ -f "$MANIFEST" ] || { echo "$MANIFEST missing"; exit 1; }
cd "$CLONE"
[ "$(git describe --tags --exact-match 2>/dev/null)" = "$TAG" ] || { echo "$CLONE is not at $TAG"; exit 1; }
git diff --quiet HEAD -- . || { echo "tracked files differ from $TAG"; exit 1; }
mkdir -p logs
N=$(wc -l < "$MANIFEST")

submit() {  # submit CPUTAG PARTITION CMAKE_EXTRA VARIANTS EXP
  local t=$1 part=$2 extra=$3 var=$4 exp=$5 b j a
  b="build-cpu-$t"
  # shellcheck disable=SC2086
  j=$(sbatch --parsable -J "gespmm-XBb$t" -p "$part" -N 1 --exclusive -t 00:40:00 -o "logs/xb_build_${t}_%j.out" --wrap "
set -eo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
hostname
lscpu | sed -n \"s/^Model name: *//p\"
lscpu | grep -o -w -E \"avx512f|avx512_bf16|avx512bw|avx512vl|amx_bf16|avx2\" | sort -u | tr \"\\n\" \" \"; echo
cmake -S . -B $b -DCMAKE_BUILD_TYPE=Release -DGESPMM_ENABLE_CUDA=OFF -DGESPMM_CPU_MARCH=native $extra
cmake --build $b -j 16 --target bench_cpu test_cpu
$b/test_cpu
echo build and test_cpu done")
  j=${j%%;*}
  a=$(EXP="$exp" MANIFEST="$MANIFEST" BUILD="$b" VARIANTS="$var" NS="$NS" THREADS=16 \
      sbatch --parsable --export=ALL -p "$part" --exclusive -t 01:00:00 --array="0-$((N - 1))%4" \
      --dependency="afterok:$j" -J "gespmm-XB$t" scripts/slurm/cpu_array.sbatch)
  echo "XB $t ($part): build $j, array ${a%%;*} -> $exp"
}

case "$ONLY" in all | skx)
  submit skx skylake "-DGESPMM_ENABLE_AOCL=OFF" default CFX_skx ;;
esac
case "$ONLY" in all | siena)
  submit siena siena "" default,aocl CFX_siena ;;
esac
