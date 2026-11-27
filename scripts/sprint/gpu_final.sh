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
# DEP adds --dependency=afterok:DEP (ARC ignores SBATCH_DEPENDENCY); BEGIN adds --begin (R1: replicas on other days).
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
opt=()
[ -n "${DEP:-}" ] && opt+=(--dependency="afterok:$DEP")
[ -n "${BEGIN:-}" ] && opt+=(--begin="$BEGIN")
arr() {  # arr EXP PARTITION CONC DEVICE_NAME BUILD VARIANTS NS EXTRA [more sbatch args]
  local e=$1 p=$2 c=$3 d=$4 b=$5 v=$6 ns=$7 x=$8; shift 8
  local j
  j=$(EXP=$e MANIFEST="$MAN" BUILD=$b VARIANTS="$v" NS="$ns" EXTRA="$x" DEVICE_NAME="$d" \
      sbatch --parsable --export=ALL "${opt[@]}" -p "$p" "$@" --array="0-$((n - 1))%$c" -J "gespmm-$e" \
      scripts/slurm/gpu_array.sbatch)
  echo "$e ${j%%;*}"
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
  *) sed -n '2,21p' "$0"; exit 2 ;;
esac
