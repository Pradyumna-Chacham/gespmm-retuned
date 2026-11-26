#!/usr/bin/env bash
# GPU part, selector retrain (docs/review/SEL2_SPEC.md; issues 1, 2 and 5 of the fix-first triage).
#   bash scripts/sprint/gpu_z2.sh sweep     Z2: a fixed list of row-split and merge-path candidates, timed on every
#                                           (matrix, N) with cusparse / auto / selector / rulebook in the same process,
#                                           so the new portfolio selector trains on complete measurements
#   bash scripts/sprint/gpu_z2.sh confirm   Z3: after retraining and rebuilding, the deployed auto / selector /
#                                           rulebook against cuSPARSE, same run, on all 118
# (ARC login node, after scripts/sync_arc.sh; submits only)
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
NS="16,32,64,128,256,512"
# Candidates: the configs that were within 3 % of the per-cell best most often in Z1 (per N), the deployed kNN
# portfolio, R1's merge configs (CF 2 / RPB 2 / VEC 1, items 32, SUB 8 / 16 / 32), and items 64 / 256 / 512
# variants of the strongest merge configs. A label invalid at some N gives an `unsupported` row there.
C=""
for v in \
  crc_cf2_rpb2_v1_ldg1_sw0_sub8_mp128 crc_cf2_rpb4_v2_ldg1_sw0_sub8_mp32 crc_cf2_rpb4_v1_ldg1_sw0_sub8_mp32 \
  crc_cf2_rpb2_v1_ldg1_sw0_sub8 crc_cf2_rpb4_v1_ldg1_sw0_sub8_mp128 crc_cf2_rpb4_v1_ldg1_sw0_sub8 \
  crc_cf1_rpb4_v2_ldg1_sw0_sub8 crc_cf2_rpb2_v1_ldg1_sw0_sub8_mp32 crc_cf2_rpb2_v2_ldg1_sw0_sub8_mp128 \
  crc_cf2_rpb4_v1_ldg1_sw0_sub16_mp32 crc_cf2_rpb4_v1_ldg1_sw0_sub16 crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp128 \
  crc_cf2_rpb2_v1_ldg1_sw0_sub16 crc_cf1_rpb4_v2_ldg1_sw0_sub16_mp32 crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp32 \
  crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp64 crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp256 \
  crc_cf1_rpb1_v1_ldg1_sw0 crc_cf1_rpb2_v1_ldg1_sw0 crc_cf2_rpb2_v1_ldg1_sw0 crc_cf2_rpb1_v2_ldg1_sw0 \
  crc_cf2_rpb1_v4_ldg1_sw0 crc_cf1_rpb1_v2_ldg1_sw0 \
  crc_cf2_rpb2_v1_ldg1_sw0_mp32 crc_cf2_rpb4_v1_ldg1_sw0_mp128 crc_cf2_rpb2_v1_ldg1_sw0_mp128 \
  crc_cf2_rpb4_v4_ldg1_sw0_mp32 crc_cf2_rpb4_v1_ldg1_sw0_mp32 crc_cf1_rpb2_v1_ldg1_sw0_mp128 \
  crc_cf2_rpb4_v2_ldg1_sw0_mp128 crc_cf1_rpb2_v4_ldg1_sw0_mp128 crc_cf2_rpb4_v1_ldg1_sw0_mp256 \
  crc_cf2_rpb4_v1_ldg1_sw0_mp512 \
  crc_cf2_rpb8_v1_ldg1_sw0 crc_cf1_rpb4_v1_ldg1_sw0_sub16 crc_cf2_rpb4_v2_ldg1_sw0_sub8 \
  crc_cf1_rpb1_v1_ldg1_sw0_sub16; do
  C="$C,$v"
done
case "${1:-}" in
  sweep)
    n=$(wc -l < "$MAN")
    a=$(EXP=Z2 MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,selector,rulebook$C" NS="$NS" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-Z2 scripts/slurm/gpu_array.sbatch)
    echo "Z2 ${a%%;*}" ;;
  confirm)
    n=$(wc -l < "$MAN")
    a=$(EXP=Z3 MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,selector,rulebook" NS="$NS" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-Z3 scripts/slurm/gpu_array.sbatch)
    echo "Z3 ${a%%;*}" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
