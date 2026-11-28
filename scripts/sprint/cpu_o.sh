#!/usr/bin/env bash
# CPU part, phase O (docs/review/CPU.md section 2, spec docs/review/CPU_O_SPEC.md): one sweep per optimisation, each
# measured against its base variants (omp:dynamic:64, merge) and mkl in the same bench_cpu process. Run on the ARC login
# node from ~/gespmm-retuned after `bash scripts/sync_arc.sh`. Submits only. Same nodes as cpu_p0.sh: the EPYC 9115 hosts
# c0-c3, c54-c56, never the 5060 Ti / RTX PRO 6000 hosts.
#   bash scripts/sprint/cpu_o.sh build             CPUBUILD: build-cpu (bench_cpu, test_cpu, relabel) + test_cpu (AVX-512 paths run here)
#   [DEP=id] bash ... o1                           O1 +nt / +ntauto   (variant group o1)  -> results/raw/O1p (profile set), O1s (scaling set)
#   [DEP=id] bash ... o3                           O3 +pf<d>[t0|t1]   (group o3)          -> O3p, O3s
#   [DEP=id] bash ... o4                           O4 +kpauto / +kp<P> (group o4)         -> O4p, O4s
#   [DEP=id] bash ... o6                           O6 +bf16           (group o6)          -> O6p, O6s
#   [DEP=id] bash ... o5                           O5 reordering: the default group on the locality manifest (<base>@<order>
#                                                  matrices, scripts/data/gen_locality.sh) -> O5, plus the relabel wall time per
#                                                  matrix -> results/raw/O5/relabel_time.csv (break-even data)
#   bash ... all                                   build, then o1 o3 o4 o6 o5 (all after the build)
# Every sweep: all six N, 16 threads, OMP_PROC_BIND=spread (C4, D-201: spread is the fair binding at 16 threads and
# avoids the one-CCD bandwidth cap of close); BIND=close in the environment overrides it. The profile set is
# $MD/profile.txt, the scaling set $MD/scaling.txt (the >L3 matrices are in the scaling set).
# BUILD_DIR=<dir> (default build-cpu): build into / run from that tree. O5_VARIANTS overrides the o5 variant list.
# DEP adds --dependency=afterok:DEP (ARC ignores SBATCH_DEPENDENCY).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
NODES=(-p turin -x "c[4-10,27,29,50-53,58-59]")   # turin minus the 5060 Ti and RTX PRO 6000 hosts = c0-c3, c54-c56
B="${BUILD_DIR:-build-cpu}"
MD="$HOME/gespmm-data/manifests/nov2026"
NS="16,32,64,128,256,512"
BIND="${BIND:-spread}"
opt=()
[ -n "${DEP:-}" ] && opt+=(--dependency="afterok:$DEP")
arr() {  # arr EXP MANIFEST CONC TIME VARIANTS THREADS [VAR=value ...]: cpu_array.sbatch over a manifest
  local e=$1 m=$2 c=$3 t=$4 v=$5 th=$6 n j; shift 6
  [ -s "$m" ] || { echo "missing manifest $m" >&2; exit 1; }
  n=$(wc -l < "$m")
  j=$(env "$@" EXP="$e" MANIFEST="$m" BUILD=$B VARIANTS="$v" NS="$NS" THREADS="$th" \
      sbatch --parsable --export=ALL "${opt[@]}" "${NODES[@]}" -t "$t" --array="0-$((n - 1))%$c" -J "gespmm-$e" \
      scripts/slurm/cpu_array.sbatch)
  echo "$e ${j%%;*}"
}
build() {
  local j
  j=$(sbatch --parsable "${opt[@]}" "${NODES[@]}" -N 1 --exclusive -t 00:40:00 -J gespmm-CPUBUILD -o "logs/cpubuild_%j.out" --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 | grep -E \"MKL|AOCL|Error\" || true
cmake --build $B -j 16 --target bench_cpu test_cpu relabel
$B/test_cpu
echo \"built $B at \$(git rev-parse --short HEAD) on \$(hostname)\"")
  echo "${j%%;*}"
}
sweep() {  # sweep TAG GROUP: the group on the profile set (p) and on the scaling set (s)
  arr "${1}p" "$MD/profile.txt" 3 03:00:00 "$2" 16 BIND="$BIND"
  arr "${1}s" "$MD/scaling.txt" 3 06:00:00 "$2" 16 BIND="$BIND"
}
cenv() {  # cenv VAR: a setting from scripts/campaign.env (GESPMM_DATA set as on ARC)
  ( export GESPMM_DATA="$HOME/gespmm-data"; source scripts/campaign.env; eval "echo \"\${$1}\"" )
}
o5() {
  local LM j
  LM=$(cenv LOCALITY_MANIFEST); [ -s "$LM" ] || { echo "no locality manifest $LM (scripts/data/gen_locality.sh)"; exit 1; }
  arr O5 "$LM" 3 08:00:00 "${O5_VARIANTS:-default}" 16 BIND="$BIND"
  # break-even data: wall time of tools/relabel per matrix (it writes the three orders random, degree, rcm in one run and
  # does not time them separately, so this is an upper bound for any single order; includes .csrbin load and save)
  j=$(sbatch --parsable "${opt[@]}" "${NODES[@]}" -N 1 --exclusive -t 01:00:00 -J gespmm-O5relabel \
      -o "logs/o5relabel_%j.out" --wrap "source scripts/env_arc.sh >/dev/null 2>&1; BUILD_DIR=$B bash scripts/sprint/cpu_o.sh relabel-run")
  echo "O5relabel ${j%%;*}"
}
relabel_run() {  # runs inside the O5relabel job
  local out=results/raw/O5 T m src t0 t1 hdr
  mkdir -p "$out"; T=$(mktemp -d)
  echo "matrix,M,nnz,relabel_s_all3orders" > "$out/relabel_time.csv"
  while read -r m; do
    [[ -z "$m" || "$m" == \#* ]] && continue
    src=$(ls "$HOME"/gespmm-data/*/"$m.csrbin" 2>/dev/null | grep -v /locality/ | head -1 || true)
    [ -n "$src" ] || { echo "missing $m" >&2; continue; }
    t0=$(date +%s.%N)
    "$B/relabel" "$src" "$T" > "$out/relabel_$m.txt" || { echo "relabel failed on $m" >&2; continue; }
    t1=$(date +%s.%N)
    hdr=$(od -An -t d8 -j 4 -N 24 "$src" | tr -s ' \n' ' ' | awk '{print $1 "," $3}')   # M, nnz from the .csrbin header
    echo "$m,$hdr,$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')" >> "$out/relabel_time.csv"
    rm -f "$T"/*.csrbin
  done < scripts/sets/locality15.txt
  rm -rf "$T"
}
case "${1:-}" in
  build) echo "CPUBUILD $(build)" ;;
  o1) sweep O1 o1 ;;
  o3) sweep O3 o3 ;;
  o4) sweep O4 o4 ;;
  o6) sweep O6 o6 ;;
  o5) o5 ;;
  relabel-run) relabel_run ;;
  all)
    b=$(build); echo "CPUBUILD $b"
    opt=(--dependency="afterok:$b")
    sweep O1 o1; sweep O3 o3; sweep O4 o4; sweep O6 o6; o5 ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac
