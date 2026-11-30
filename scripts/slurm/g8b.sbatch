#!/usr/bin/env bash
#SBATCH -J gespmm-G8b
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o logs/g8b_%j.out
# T3 (docs/review/FINISH.md): where in nvcc does the authors' loop lose its unrolling for sm_120, and does any toolkit fix it?
#   sbatch scripts/slurm/g8b.sbatch        (from ~/gespmm-retuned after scripts/sync_arc.sh)
# (1) every toolkit on ARC that can target sm_120 (CUDA 12.8 .. 13.3): tools/legacy_ablation.cu for sm_120, per-kernel
#     LDG / FFMA counts, and a timing run on D-181's 8 matrices.
# (2) stage test with CUDA 12.9: PTX for compute_89 and for compute_120 (ld.global per kernel = the front end's unrolling),
#     and compute_89 PTX assembled by ptxas for sm_120 (-gencode arch=compute_89,code=sm_120): LDG count + timing.
#     Many LDGs and fast -> the front end (NVVM)'s sm_120 decision is the cause; few -> ptxas.
# (3) the oldest toolkit on ARC (CUDA 12.2) for sm_75 / sm_86 / sm_89: LDG counts only (no such GPU on this node).
# Results: results/raw/G8b/<tag>/{sass_counts.txt,ablation.csv}, ptx_counts.txt, env.txt.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
OUT=results/raw/G8b; mkdir -p $OUT build-g8b
MATS=amazon0601,cit-Patents,com-Youtube,cora,email-EuAll,roadNet-CA,web-Google,wiki-Talk
NS=16,32,64,128,512
SDK=/opt/nvidia/hpc_sdk/Linux_x86_64
{ date -Is; hostname; git rev-parse --short HEAD; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $OUT/env.txt

sass_counts() {  # sass_counts CUOBJDUMP BINARY ARCH -> per-kernel LDG / FFMA
  "$1" -sass -arch "$3" "$2" | awk '
    /Function :/ { if (f) print f, "LDG=" l, "FFMA=" m; f=$0; sub(/.*Function : /, "", f); l=0; m=0; next }
    /LDG/ { l++ } /FFMA/ { m++ }
    END { if (f) print f, "LDG=" l, "FFMA=" m }' | c++filt
}
run() {  # run TAG BINARY CUDA_DIR
  LD_LIBRARY_PATH=$3/lib64:${LD_LIBRARY_PATH:-} ./$2 --manifest $HOME/gespmm-data/manifest.txt --matrices $MATS --N $NS \
    > $OUT/$1/ablation.csv 2> $OUT/$1/run.err || echo "run $1 failed (see run.err)"
}

# (1) every sm_120-capable toolkit
for v in 25.3:12.8 25.5:12.9 25.9:13.0 26.1:13.1 26.5:13.2 26.9:13.3; do
  IFS=: read hpc cu <<< "$v"; tag=cu${cu/./}
  CU=$SDK/$hpc/cuda/$cu; mkdir -p $OUT/$tag
  echo "$tag $($CU/bin/nvcc --version | tail -1)" >> $OUT/env.txt
  $CU/bin/nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude -Igpu tools/legacy_ablation.cu -o build-g8b/la_$tag 2> $OUT/$tag/build.err \
    || { echo "build $tag failed"; continue; }
  sass_counts $CU/bin/cuobjdump build-g8b/la_$tag sm_120 > $OUT/$tag/sass_counts.txt
  run $tag build-g8b/la_$tag $CU
done

# (2) stage test, CUDA 12.9
CU=$SDK/25.5/cuda/12.9
for a in 89 120; do
  $CU/bin/nvcc -O3 -std=c++17 -arch=compute_$a -ptx -Iinclude -Igpu tools/legacy_ablation.cu -o build-g8b/la_c$a.ptx
done
for a in 89 120; do  # ld.global per .entry in the PTX
  awk -v a=$a '/\.entry/ { if (f) print a, f, "ld.global=" l; f=$3; sub(/\(.*/, "", f); l=0; next }
               /ld\.global/ { l++ } END { if (f) print a, f, "ld.global=" l }' build-g8b/la_c$a.ptx | c++filt
done > $OUT/ptx_counts.txt
mkdir -p $OUT/ptx89_sm120
$CU/bin/nvcc -O3 -std=c++17 -gencode arch=compute_89,code=sm_120 -Iinclude -Igpu tools/legacy_ablation.cu \
  -o build-g8b/la_ptx89_sm120 2> $OUT/ptx89_sm120/build.err && {
  sass_counts $CU/bin/cuobjdump build-g8b/la_ptx89_sm120 sm_120 > $OUT/ptx89_sm120/sass_counts.txt
  run ptx89_sm120 build-g8b/la_ptx89_sm120 $CU; } || echo "build ptx89_sm120 failed"

# (3) oldest toolkit, older architectures (counts only)
CU=$SDK/23.7/cuda/12.2; mkdir -p $OUT/cu122_old
echo "cu122 $($CU/bin/nvcc --version | tail -1)" >> $OUT/env.txt
$CU/bin/nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 -Iinclude -Igpu tools/legacy_ablation.cu -o build-g8b/la_cu122 2> $OUT/cu122_old/build.err && {
  for s in sm_75 sm_86 sm_89; do sass_counts $CU/bin/cuobjdump build-g8b/la_cu122 $s | sed "s/^/$s /"; done > $OUT/cu122_old/sass_counts.txt
  # the same arches with 12.9, for a same-arch comparison
  C9=$SDK/25.5/cuda/12.9
  $C9/bin/nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -Iinclude -Igpu tools/legacy_ablation.cu -o build-g8b/la_cu129_old 2>/dev/null &&
  for s in sm_75 sm_86 sm_89; do sass_counts $C9/bin/cuobjdump build-g8b/la_cu129_old $s | sed "s/^/$s /"; done > $OUT/cu122_old/sass_counts_cu129.txt
} || echo "build cu122 failed"
touch $OUT/DONE
echo done
