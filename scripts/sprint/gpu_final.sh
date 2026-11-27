#!/usr/bin/env bash
# GPU final campaign from the v2.0-gpu tag (docs/review/GPU.md "Final campaign", D-198). Run on the ARC login node
# from the clean clone ~/gespmm-final (checked out at v2.0-gpu; this script and results/campaign/final/sel_train are
# copied in, everything else is the tag), so every number comes from one commit. Submits only.
#   bash scripts/sprint/gpu_final.sh build              FBUILD: build-arc (deployed headers) + build-arc-seltrain
#                                                       (selector trained on the Z2 training split, nov2026 train-split
#                                                       rulebook) + tests; R3: SASS hash vs ~/gespmm-retuned/build-arc
#   [DEP=id] [BEGIN=time] REP=1|2|3 bash ... headline   H<REP>: same-run headline (G1 method) on the 5060 Ti, all 118:
#                                                       legacy, paper, cusparse, selector, rulebook, auto, warm + cold +
#                                                       graph, build-arc-seltrain (held-out honest on the 27 test
#                                                       matrices); H<REP>b: bf16 cusparse / auto / auto_v1
#   [DEP=id] bash ... pro6000                           HP27 / HP59: the H set on each RTX PRO 6000 node (c27, c59)
#   [DEP=id] bash ... xgen                              G7 / F21: paper, cusparse, selector, rulebook, auto, warm, on
#                                                       P4000, 2080 Super, A4000, 4060 Ti (5060 Ti = H1, PRO 6000 = HP*)
#   [DEP=id] bash ... search                            FS: full search (Y2 recipe: autotune + merge-top 3 + bin-top 3),
#                                                       warm + cold, 5060 Ti, deployed build
#   DEP=<FS job id> bash ... best                       FBEST: best_configs.py on FS (row,merge,bin) -> results/campaign/final/best_configs
#                                                       (step.sbatch; DEPTYPE defaults to afterany here: FS has OOM task failures)
#   [DEP=id] bash ... f25                               fin_F25 = X14: vertex order (locality manifest), legacy2,cusparse + autotune
#   [DEP=id] bash ... f27                               fin_F27 / fin_F27b = X17: fp16 / bf16 on sub20, cusparse,paper,selector + autotune
#   DEP=<FBEST job id> bash ... f28                     fin_F28 = X15: SM-count scaling (smscale set, cusparse + best configs)
#   DEP=<FBEST job id> bash ... ncu                     fin_G6 = Y6: Nsight Compute counters (profile set, paper,cusparse + best)
#   [DEP=id] bash ... e2e                               G9F: end-to-end GCN, 3 GPU types (scripts/sprint/gpu_p0_g9_run.sh, EXP=G9F)
# DEP adds --dependency=DEPTYPE:DEP (DEPTYPE default afterok; ARC ignores SBATCH_DEPENDENCY); BEGIN adds --begin (R1: replicas on other days).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
[ "$(git describe --tags --exact-match 2>/dev/null)" = "v2.0-gpu" ] || { echo "not at v2.0-gpu: run from the clean clone"; exit 1; }
git diff --quiet HEAD -- . || { echo "tracked files differ from v2.0-gpu"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
n=$(wc -l < "$MAN")
NS="16,32,64,128,256,512"
HV="legacy,paper,cusparse,selector,rulebook,auto"
[ "${1:-}" = best ] && DEPTYPE="${DEPTYPE:-afterany}"
opt=()
[ -n "${DEP:-}" ] && opt+=(--dependency="${DEPTYPE:-afterok}:$DEP")
[ -n "${BEGIN:-}" ] && opt+=(--begin="$BEGIN")
arr() {  # arr EXP PARTITION CONC DEVICE_NAME BUILD VARIANTS NS EXTRA [more sbatch args]
  local e=$1 p=$2 c=$3 d=$4 b=$5 v=$6 ns=$7 x=$8; shift 8
  local j
  j=$(EXP=$e MANIFEST="$MAN" BUILD=$b VARIANTS="$v" NS="$ns" EXTRA="$x" DEVICE_NAME="$d" \
      sbatch --parsable --export=ALL "${opt[@]}" -p "$p" "$@" --array="0-$((n - 1))%$c" -J "gespmm-$e" \
      scripts/slurm/gpu_array.sbatch)
  echo "$e ${j%%;*}"
}
arrm() {  # arrm MANIFEST then arr's arguments: arr on another manifest
  local MAN=$1 n; shift
  n=$(wc -l < "$MAN")
  arr "$@"
}
fman() {  # fman SETFILE NAME: the nov2026 resolved manifest if present, else resolve the set file into manifests/final
  local nov="$HOME/gespmm-data/manifests/nov2026/$2.txt" out="$HOME/gespmm-data/manifests/final/$2.txt"
  if [ -s "$nov" ]; then echo "$nov"; return; fi
  GESPMM_DATA="$HOME/gespmm-data" bash scripts/profile/make_manifest.sh "$1" "$out" >&2 && [ -s "$out" ] \
    || { echo "manifest $2: no $nov and $1 does not resolve" >&2; return 1; }
  echo "$out"
}
cenv() {  # cenv VAR: a setting from scripts/campaign.env (GESPMM_DATA set as on ARC)
  ( export GESPMM_DATA="$HOME/gespmm-data"; source scripts/campaign.env; eval "echo \"\${$1}\"" )
}
FBEST=results/campaign/final/best_configs
need_best() {  # with DEP the files come from that job (gpu_array.sbatch reads BEST_DIR when each task starts)
  [ -n "${DEP:-}" ] && return 0
  ls "$FBEST"/*.txt >/dev/null 2>&1 || { echo "no $FBEST/*.txt: run best (DEP=FS id), then use DEP=<FBEST id>"; exit 1; }
}
case "${1:-}" in
  build)
    [ -s results/campaign/final/sel_train/selector_generated.hpp ] || { echo "missing results/campaign/final/sel_train"; exit 1; }
    j=$(sbatch --parsable "${opt[@]}" -J gespmm-FBUILD -p rtx5060ti16g -N 1 --exclusive -t 01:30:00 -o logs/fbuild_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
bash scripts/arc/build.sh
BUILD_DIR=build-arc-seltrain bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR=\$(pwd)/results/campaign/final/sel_train
build-arc-seltrain/test_selector && build-arc-seltrain/test_rulebook
ctest --test-dir build-arc --output-on-failure -R \"kernels|smoke|selector|rulebook\"
mkdir -p results/raw/R3
h() { cuobjdump -sass \"\$1\" | sed -E \"s/_GLOBAL__N__[0-9a-f_]+/_ANON_/g\" | md5sum | cut -d\" \" -f1; }  # anonymous-namespace names embed a per-path hash
{ echo \"tag \$(git rev-parse --short HEAD)\"
  echo \"clean clone build-arc/bench_gpu \$(h build-arc/bench_gpu)\"
  echo \"working tree ~/gespmm-retuned/build-arc/bench_gpu \$(h \$HOME/gespmm-retuned/build-arc/bench_gpu)\"
} | tee results/raw/R3/sass_hash.txt
[ \$(awk \"NR>1{print \\\$NF}\" results/raw/R3/sass_hash.txt | sort -u | wc -l) = 1 ] && echo \"R3 SASS identical\" || echo \"R3 SASS DIFFERS\"")
    echo "FBUILD ${j%%;*}" ;;
  headline)
    r="${REP:?REP=1|2|3}"
    arr "H$r" rtx5060ti16g 9 5060 build-arc-seltrain "$HV" "$NS" "--timing cold,graph"
    arr "H${r}b" rtx5060ti16g 9 5060 build-arc-seltrain "cusparse,auto,auto_v1" "32,64,128,512" "--precision bf16" ;;
  pro6000)
    for node in c27 c59; do
      arr "HP${node#c}" rtx6000 1 "PRO 6000" build-arc-seltrain "$HV" "$NS" "--timing cold,graph" --nodelist="$node"
    done ;;
  xgen)
    arr XP4 p4000 4 P4000 build-arc "paper,cusparse,selector,rulebook,auto" "$NS" ""
    arr X2080 rtx2080super 1 2080 build-arc "paper,cusparse,selector,rulebook,auto" "$NS" ""
    arr XA4 a4000 4 A4000 build-arc "paper,cusparse,selector,rulebook,auto" "$NS" ""
    arr X4060 rtx4060ti16g 6 4060 build-arc "paper,cusparse,selector,rulebook,auto" "$NS" "" ;;
  search)
    arr FS rtx5060ti16g 9 5060 build-arc "paper,cusparse,selector,rulebook,auto" "$NS" \
      "--autotune --merge-top 3 --bin-top 3 --timing cold" ;;
  best)
    : "${DEP:?DEP=<FS job id>}"
    mkdir -p results/campaign/final
    j=$(STEP_NAME=FBEST STEP_DONE=results/campaign/final/BEST.done \
        STEP_CMD="python3 scripts/analysis/best_configs.py --exp FS --decomps row,merge,bin --out $FBEST" \
        sbatch --parsable --export=ALL "${opt[@]}" -J gespmm-FBEST -t 00:20:00 scripts/slurm/step.sbatch)
    echo "FBEST ${j%%;*}" ;;
  f25)
    LM=$(cenv LOCALITY_MANIFEST); [ -s "$LM" ] || { echo "no locality manifest $LM (scripts/data/gen_locality.sh)"; exit 1; }
    arrm "$LM" fin_F25 rtx5060ti16g 9 5060 build-arc "legacy2,cusparse" "$NS" "--autotune" ;;
  f27)
    SM=$(fman "$(cenv SET_SUB20)" sub20)
    arrm "$SM" fin_F27 rtx5060ti16g 9 5060 build-arc "cusparse,paper,selector" "$NS" "--autotune --precision f16"
    arrm "$SM" fin_F27b rtx5060ti16g 9 5060 build-arc "cusparse,paper,selector" "$NS" "--autotune --precision bf16" ;;
  f28)
    need_best
    SM=$(fman "$(cenv SET_SMSCALE)" smscale)
    BEST_DIR="$FBEST" arrm "$SM" fin_F28 rtx5060ti16g 9 5060 build-arc "cusparse" "128,512" "--sm-counts $(cenv SM_COUNTS)" ;;
  ncu)
    need_best
    PM=$(fman "$(cenv SET_PROFILE)" profile)
    j=$(EXP=fin_G6 MANIFEST="$PM" VARIANTS="paper,cusparse" NS="$(cenv NS_NCU)" MODE=counters BEST_DIR="$FBEST" \
        sbatch --parsable --export=ALL "${opt[@]}" --array="0-$(($(wc -l < "$PM") - 1))%$(cenv NCU_CAP)" -J gespmm-fin_G6 \
        scripts/slurm/ncu_array.sbatch)
    echo "fin_G6 ${j%%;*}" ;;
  e2e)
    # the tag's gpu_p0_g9_run.sh predates EXP / G9_SBATCH: the parametrised copy (main) is installed in the clone as an
    # untracked gpu_final_g9.sh, so the tracked tree still equals v2.0-gpu
    g9=scripts/sprint/gpu_final_g9.sh
    [ -f "$g9" ] || { echo "missing $g9 (scp main's scripts/sprint/gpu_p0_g9_run.sh there)"; exit 1; }
    EXP=G9F G9_SBATCH="${opt[*]:-}" bash "$g9" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
