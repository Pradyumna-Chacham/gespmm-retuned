#!/usr/bin/env bash
# GPU part, O5 (docs/review/O5_SPEC.md): fp16 / bf16 features (B and C in 2 bytes, fp32 accumulation) for the row split
# and the merge path, `auto` included.
#   bash scripts/sprint/gpu_o5.sh build     one job: build-arc, ctest (kernels incl. the bitwise lowp tests), smoke f32 / f16 / bf16
#   bash scripts/sprint/gpu_o5.sh full      two arrays over all 118 (results/raw/O5h fp16, results/raw/O5b bf16), build-arc as built
#   bash scripts/sprint/gpu_o5.sh gcn       one job: GCN training, ours_auto in f32 / bf16 (autocast), seeds 0,1,2 (results/raw/O5g)
# (ARC login node, after scripts/sync_arc.sh; submits only)
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"  # the O2 manifest (118 matrices)
# A fixed merge config (MODE 0, CF 2 / RPB 4 / VEC 1 / SUB 32, 32 items), so the merge kernel runs on every smoke matrix.
M=crc_cf2_rpb4_v1_ldg1_sw0_mp32
SV="cusparse,auto,auto_vx2,crc_cf2_rpb4_v1_ldg1_sw0,$M"

# Python block run inside the build job (double quotes only, no backslashes or dollar signs).
read -r -d '' SMOKEPY <<'EOF' || true
import csv, glob
cols = ["variant", "N", "time_ms_med", "correct", "status"]
for f in sorted(glob.glob("results/raw/O5_smoke/*/gpu_*.csv")):
    print(f)
    print(",".join(cols))
    for r in csv.DictReader(open(f)):
        print(",".join(str(r.get(c, "?")) for c in cols))
EOF
# the smoke block, run inside the build job (after env_arc.sh): one pass per precision
SMOKE="
rm -rf results/raw/O5_smoke
for prec in f32 f16 bf16; do
  mkdir -p results/raw/O5_smoke/\$prec
  for m in cora web-Google roadNet-CA wiki-Talk; do
    p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
    ./build-arc/bench_gpu --matrix \"\$p\" --N 32,128,512 --variants $SV --timing warm --exp O5_smoke --precision \$prec \
      --device-name 5060 --out results/raw/O5_smoke/\$prec/gpu_\$m.csv || echo \"smoke aborted on \$m (\$prec)\"
  done
done
python - <<\\PYEOF
$SMOKEPY
PYEOF"
case "${1:-}" in
  build)
    j=$(sbatch --parsable -J gespmm-O5b -p rtx5060ti16g -N 1 --exclusive -t 01:00:00 -o logs/o5build_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
SECONDS=0
bash scripts/arc/build.sh
echo \"build time: \${SECONDS} s\"
ctest --test-dir build-arc --output-on-failure -R \"kernels|smoke\" || echo ctest reported failures
$SMOKE")
    echo "O5 build ${j%%;*}" ;;
  full)
    n=$(wc -l < "$MAN")
    a=$(EXP=O5h EXTRA="--precision f16" MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,auto_vx2" NS="64,128,512,32" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-O5h scripts/slurm/gpu_array.sbatch)
    b=$(EXP=O5b EXTRA="--precision bf16" MANIFEST="$MAN" BUILD=build-arc VARIANTS="cusparse,auto,auto_vx2" NS="64,128,512,32" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-O5b scripts/slurm/gpu_array.sbatch)
    echo "O5h ${a%%;*}  O5b ${b%%;*}" ;;
  gcn)
    # graphs: ogbn-arxiv if its csrbin is on disk, else the G9 graph amazon0601 in its place
    GR=cora,citeseer,pubmed
    if ls "$HOME"/gespmm-data/*/ogbn-arxiv.csrbin >/dev/null 2>&1; then GR="$GR,ogbn-arxiv"; else GR="$GR,amazon0601"; echo "no ogbn-arxiv.csrbin: using amazon0601 (a G9 graph)"; fi
    mkdir -p results/raw/O5g
    j=$(sbatch --parsable -J gespmm-O5g -p rtx5060ti16g -N 1 --exclusive -t 04:00:00 -o logs/o5gcn_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_pyg_env
for prec in f32 bf16; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python torch_ext/bench_gcn.py --exp O5g --graphs $GR --hidden 64,256 \
    --backends ours_auto --precision \$prec --out results/raw/O5g/gcn_\$prec.csv --seeds 0,1,2 --loss-curve results/raw/O5g/loss_\$prec.csv
done")
    echo "O5 gcn ${j%%;*}" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
