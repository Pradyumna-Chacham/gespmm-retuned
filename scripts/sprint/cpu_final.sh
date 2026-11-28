#!/usr/bin/env bash
# CPU final campaign (CPU.md "Freeze" / "Final campaign", FINISH.md), from the CPU freeze tag in a clean clone, so every
# CPU number comes from one commit (as the GPU's D-198). Run on the ARC login node. Submits only (clone is git only).
#   TAG=v2.0-cpu bash scripts/sprint/cpu_final.sh clone     ~/gespmm-cpufinal: local clone of ~/gespmm-retuned at TAG
#   bash ... build                CFBUILD: build-cpu-final (AOCL on) + test_cpu; R3: .text hash of two clean builds
#   [BEGIN=time] REP=1|2|3 bash ... headline
#                                 CF<REP> (Y7 equivalent, R2 replica): all 118 matrices, all six N, 16 threads,
#                                 VARIANTS=$FINAL (default: default,aocl, i.e. ours + mkl + aocl in one process);
#                                 each replica on its own node pair (1: c0-c1, 2: c2-c3, 3: c54-c56)
#   bash ... scaling              CFSc / CFSs (Y8 equivalent): scaling set, threads 1-16, close and spread, PERF_FREQ=1
#   ABL="lab1,lab2,..." bash ... ablation
#                                 CFA: leave-one-out labels (each accepted O-item off in turn) + the frozen default,
#                                 profile set (18 matrices), all six N, 16 threads
# FINAL / ABL: comma lists of bench_cpu labels or groups. DEP adds --dependency=afterok:DEP. Runs from ~/gespmm-cpufinal.
set -euo pipefail
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
CLONE="$HOME/gespmm-cpufinal"
TAG="${TAG:-v2.0-cpu}"
MD="$HOME/gespmm-data/manifests/nov2026"
NS="16,32,64,128,256,512"
B=build-cpu-final
FINAL="${FINAL:-default,aocl}"
EPYC="c[0-3,54-56]"
opt=()
[ -n "${DEP:-}" ] && opt+=(--dependency="afterok:$DEP")
[ -n "${BEGIN:-}" ] && opt+=(--begin="$BEGIN")

if [ "${1:-}" = clone ]; then
  [ -d "$CLONE" ] && { echo "$CLONE exists"; exit 1; }
  git clone -q "$HOME/gespmm-retuned" "$CLONE"
  git -C "$CLONE" checkout -q "$TAG"
  echo "cloned $TAG -> $CLONE at $(git -C "$CLONE" rev-parse --short HEAD)"
  exit 0
fi
cd "$CLONE"
[ "$(git describe --tags --exact-match 2>/dev/null)" = "$TAG" ] || { echo "$CLONE is not at $TAG"; exit 1; }
git diff --quiet HEAD -- . || { echo "tracked files differ from $TAG"; exit 1; }
mkdir -p logs

nodes() {  # nodes ALLOWED: -p turin minus every node not in ALLOWED (the 5060 Ti / PRO 6000 hosts are never allowed)
  echo "-p turin -x $(python3 - "$1" <<'EOF'
import re, sys
allowed = set()
for part in re.findall(r"(\d+)(?:-(\d+))?", sys.argv[1]):
    a, b = int(part[0]), int(part[1] or part[0])
    allowed |= set(range(a, b + 1))
turin = [0,1,2,3,4,5,6,7,8,9,10,27,29,50,51,52,53,54,55,56,58,59]
print("c[" + ",".join(str(n) for n in turin if n not in allowed) + "]")
EOF
)"
}
arr() {  # arr EXP MANIFEST CONC TIME VARIANTS THREADS ALLOWED [VAR=value ...]
  local e=$1 m=$2 c=$3 t=$4 v=$5 th=$6 al=$7 n j; shift 7
  n=$(wc -l < "$m")
  # shellcheck disable=SC2046
  j=$(env "$@" EXP="$e" MANIFEST="$m" BUILD=$B VARIANTS="$v" NS="$NS" THREADS="$th" \
      sbatch --parsable --export=ALL "${opt[@]}" $(nodes "$al") -t "$t" --array="0-$((n - 1))%$c" -J "gespmm-$e" \
      scripts/slurm/cpu_array.sbatch)
  echo "$e ${j%%;*}"
}

case "${1:-}" in
  build)
    # shellcheck disable=SC2046
    j=$(sbatch --parsable "${opt[@]}" $(nodes "0-3,54-56") -N 1 --exclusive -t 00:40:00 -J gespmm-CFBUILD \
        -o logs/cfbuild_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
for d in $B build-cpu-final-r3; do
  cmake -S . -B \$d -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 | grep -E \"MKL|AOCL|Error\" || true
  cmake --build \$d -j 16 --target bench_cpu test_cpu
done
$B/test_cpu
mkdir -p results/raw/R3cpu
h() { objcopy -O binary --only-section=.text \"\$1\" /dev/stdout | md5sum | cut -d\" \" -f1; }
{ echo \"tag \$(git rev-parse --short HEAD)\"
  echo \"$B/bench_cpu \$(h $B/bench_cpu)\"
  echo \"build-cpu-final-r3/bench_cpu \$(h build-cpu-final-r3/bench_cpu)\"
} | tee results/raw/R3cpu/text_hash.txt
[ \$(awk \"NR>1{print \\\$NF}\" results/raw/R3cpu/text_hash.txt | sort -u | wc -l) = 1 ] && echo \"R3 .text identical\" || echo \"R3 .text DIFFERS\"")
    echo "CFBUILD ${j%%;*}" ;;
  headline)
    r="${REP:?REP=1|2|3}"
    case "$r" in 1) al="0-1" ;; 2) al="2-3" ;; 3) al="54-56" ;; *) echo "REP=1|2|3"; exit 2 ;; esac
    arr "CF$r" "$MD/all.txt" 2 08:00:00 "$FINAL" 16 "$al" ;;
  scaling)
    arr CFSc "$MD/scaling.txt" 3 06:00:00 "$FINAL" 1,2,4,8,12,16 "0-3,54-56" BIND=close PERF_FREQ=1
    arr CFSs "$MD/scaling.txt" 3 06:00:00 "$FINAL" 1,2,4,8,12,16 "0-3,54-56" BIND=spread PERF_FREQ=1 ;;
  ablation)
    arr CFA "$MD/profile.txt" 3 02:00:00 "${ABL:?ABL=comma list of leave-one-out labels}" 16 "0-3,54-56" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
