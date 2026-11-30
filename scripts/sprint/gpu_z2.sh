#!/usr/bin/env bash
# GPU part, selector retrain (docs/review/SEL2_SPEC.md; issues 1, 2 and 5 of the fix-first triage).
#   bash scripts/sprint/gpu_z2.sh sweep     Z2: a fixed list of row-split and merge-path candidates, timed on every
#                                           (matrix, N) with cusparse / auto / selector / rulebook in the same process,
#                                           so the new portfolio selector trains on complete measurements
#   bash scripts/sprint/gpu_z2.sh sweep6000 Z2P: the same sweep on the RTX PRO 6000 (c27, c59)
#   bash scripts/sprint/gpu_z2.sh sweep2080 Z2S: the same sweep on the RTX 2080 Super (c22)
#   bash scripts/sprint/gpu_z2.sh build     rebuild build-arc in a Slurm job (+ ctest kernels / smoke / selector)
#   bash scripts/sprint/gpu_z2.sh lpbuild   rebuild + bf16 smoke (auto vs auto_vx2 / auto_v1) + PyTorch op test (D-197)
#   [DEP=<jobid>] bash scripts/sprint/gpu_z2.sh confirm
#                                           Z3: after retraining and rebuilding, the deployed auto / selector /
#                                           rulebook against cuSPARSE, same run, on all 118; Z3b: bf16 auto and
#                                           auto_vx2 on the new selector. DEP adds --dependency=afterok:DEP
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
  sweep6000)
    # Z2P: the same candidate sweep on the RTX PRO 6000 nodes (c27, c59), training data for a selector on that GPU
    # (D-204: the 5060 Ti selector ties cuSPARSE there; the per-cell best of the four policies is 1.12x)
    n=$(wc -l < "$MAN")
    a=$(EXP=Z2P MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,selector,rulebook$C" NS="$NS" DEVICE_NAME="PRO 6000" \
        sbatch --parsable --export=ALL -p rtx6000 --array="0-$((n - 1))%2" -J gespmm-Z2P scripts/slurm/gpu_array.sbatch)
    echo "Z2P ${a%%;*}" ;;
  sweep2080)
    # Z2S: the same candidate sweep on the RTX 2080 Super (c22, the only node), training data for a selector on that GPU
    # (T4: auto loses there, 0.89x, while the 2080 Super's own X13a search beats cuSPARSE at every N)
    n=$(wc -l < "$MAN")
    a=$(EXP=Z2S MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,selector,rulebook$C" NS="$NS" DEVICE_NAME="2080" \
        sbatch --parsable --export=ALL -p rtx2080super --array="0-$((n - 1))%1" -J gespmm-Z2S scripts/slurm/gpu_array.sbatch)
    echo "Z2S ${a%%;*}" ;;
  build)
    j=$(sbatch --parsable -J gespmm-Z2build -p rtx5060ti16g -N 1 --exclusive -t 01:00:00 -o logs/z2build_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
bash scripts/arc/build.sh
ctest --test-dir build-arc --output-on-failure -R \"kernels|smoke|selector\"")
    echo "Z2 build ${j%%;*}" ;;
  lpbuild)  # D-197: rebuild with doubled VEC as the lowp auto default; bf16 smoke (auto_bf16 must equal auto_vx2_bf16)
            # and the PyTorch op test (builds the extension against this tree)
    j=$(sbatch --parsable -J gespmm-lpbuild -p rtx5060ti16g -N 1 --exclusive -t 01:30:00 -o logs/lpbuild_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
bash scripts/arc/build.sh
ctest --test-dir build-arc --output-on-failure -R \"kernels|smoke|selector\"
rm -rf results/raw/LP_smoke
mkdir -p results/raw/LP_smoke
for m in cora web-Google roadNet-CA wiki-Talk; do
  p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
  ./build-arc/bench_gpu --matrix \"\$p\" --N 32,128,512 --variants cusparse,auto,auto_vx2,auto_v1 --timing warm \
    --exp LP_smoke --precision bf16 --device-name 5060 --out results/raw/LP_smoke/gpu_\$m.csv
done
python torch_ext/test_op.py")
    echo "lpbuild ${j%%;*}" ;;
  confirm)
    n=$(wc -l < "$MAN")
    dep=()
    [ -n "${DEP:-}" ] && dep=(--dependency="afterok:$DEP")
    a=$(EXP=Z3 MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,selector,rulebook" NS="$NS" \
        sbatch --parsable --export=ALL "${dep[@]}" --array="0-$((n - 1))%9" -J gespmm-Z3 scripts/slurm/gpu_array.sbatch)
    b=$(EXP=Z3b EXTRA="--precision bf16" MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,auto_vx2" \
        NS="64,128,512,32" sbatch --parsable --export=ALL "${dep[@]}" --array="0-$((n - 1))%9" -J gespmm-Z3b \
        scripts/slurm/gpu_array.sbatch)
    echo "Z3 ${a%%;*}  Z3b ${b%%;*}" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
