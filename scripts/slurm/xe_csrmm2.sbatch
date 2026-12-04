#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o logs/xe_%x_%j.out
# XE (D-221 test E): how much of the authors' 1.37-1.43x over cuSPARSE was csrmm2 (explainer page 7)?
#   sbatch -J gespmm-XE2080  -p rtx2080super -t 06:00:00 --export=ALL,PART=rtx2080super,DEV=2080  scripts/slurm/xe_csrmm2.sbatch
#   sbatch -J gespmm-XEa4000 -p a4000        -t 06:00:00 --export=ALL,PART=a4000,DEV=A4000        scripts/slurm/xe_csrmm2.sbatch
#   sbatch -J gespmm-XEp4000 -p p4000        -t 06:00:00 --export=ALL,PART=p4000,DEV=P4000        scripts/slurm/xe_csrmm2.sbatch
# PART = partition (log only), DEV = substring of the GPU name for --device-name, also the results directory suffix.
# One job per GPU, looping over nov2026/all.txt, N = 16..512:
#   csrmm2_bench   cuSPARSE 11.7.5 (csrmm2 nn / nt, generic SpMM default / ALG1 / ALG2 / ALG3), built here against pip wheels
#   bench_gpu      today's cuSPARSE 12.9 (4 algorithms), the authors' 5 kernels (legacy), ours at the paper settings (paper)
#   fma_peak       XD microbenchmark on the same GPU
# Approved downloads (D-221), from pypi.org to node-local /tmp/gespmm_xe only, never under $HOME:
#   nvidia-cusparse-cu11==11.7.5.86, nvidia-cuda-runtime-cu11==11.8.89. No internet on the node -> "E: no internet on <host>", exit 3.
# Resume: a matrix whose csrmm2_<m>.csv.done and gpu_<m>.csv.done both exist is skipped, so a resubmit continues.
# Results: results/raw/XE_${DEV}/{csrmm2_<m>.csv, gpu_<m>.csv, fma.csv, DONE}
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
source scripts/slurm/gpu_check.sh
: "${DEV:?set DEV (GPU name substring, e.g. 2080, A4000, P4000)}"
PART=${PART:-?}
OUT=results/raw/XE_${DEV}
MAN=$HOME/gespmm-data/manifests/nov2026/all.txt
BENCH=$HOME/gespmm-final/build-arc/bench_gpu
NS=16,32,64,128,256,512
mkdir -p "$OUT"
echo "$(date -Is) $(hostname) PART=$PART DEV=$DEV $(wc -l < "$MAN") matrices"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,compute_cap --format=csv,noheader
[ -x "$BENCH" ] || { echo "XE: missing $BENCH"; exit 4; }
export OMP_NUM_THREADS=16

rm -rf /tmp/gespmm_xe
mkdir -p /tmp/gespmm_xe/whl /tmp/gespmm_xe/pkg

# ---- 1. the two wheels (node-local only)
if ! PIP_NO_CACHE_DIR=1 python -m pip download --no-cache-dir --no-deps --only-binary=:all: --platform manylinux2014_x86_64 -d /tmp/gespmm_xe/whl \
     nvidia-cusparse-cu11==11.7.5.86 nvidia-cuda-runtime-cu11==11.8.89; then
  echo "E: no internet on $(hostname)"
  rm -rf /tmp/gespmm_xe
  exit 3
fi
ls -l /tmp/gespmm_xe/whl
for w in /tmp/gespmm_xe/whl/*.whl; do python -m zipfile -e "$w" /tmp/gespmm_xe/pkg || { echo "XE: unzip failed: $w"; rm -rf /tmp/gespmm_xe; exit 4; }; done
SP=/tmp/gespmm_xe/pkg/nvidia/cusparse
RT=/tmp/gespmm_xe/pkg/nvidia/cuda_runtime
ls "$SP/lib" "$RT/lib"
grep -m3 -E "define CUSPARSE_VER_(MAJOR|MINOR|PATCH)" "$SP/include/cusparse.h"

# ---- 2. build (host g++ against the CUDA 11 headers; CPATH / LIBRARY_PATH of the 12.9 toolkit are dropped for this compile)
LIBS="$SP/lib:$RT/lib"
build_csrmm2() {
  env -u CPATH -u LIBRARY_PATH g++ -O2 -std=c++17 -fopenmp -Wno-deprecated-declarations "$@" \
    -I"$SP/include" -I"$RT/include" tools/csrmm2_bench.cpp -o /tmp/gespmm_xe/csrmm2_bench \
    -L"$SP/lib" -L"$RT/lib" -l:libcusparse.so.11 -l:libcudart.so.11.0 -Wl,-rpath,"$SP/lib" -Wl,-rpath,"$RT/lib"
}
if ! build_csrmm2; then
  echo "XE: csrmm2_bench build failed; retrying without CSR_ALG3 (-DXE_NO_ALG3)"
  build_csrmm2 -DXE_NO_ALG3 || { echo "XE: csrmm2_bench build failed"; rm -rf /tmp/gespmm_xe; exit 4; }
fi
if ! nvcc -O3 -std=c++17 -arch=native tools/fma_peak.cu -o /tmp/gespmm_xe/fma_peak; then
  CC_=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
  nvcc -O3 -std=c++17 -gencode "arch=compute_$CC_,code=sm_$CC_" tools/fma_peak.cu -o /tmp/gespmm_xe/fma_peak \
    || { echo "XE: fma_peak build failed"; rm -rf /tmp/gespmm_xe; exit 4; }
fi
# the cu11 libraries are put on LD_LIBRARY_PATH only for csrmm2_bench (and its ldd); bench_gpu keeps the 12.9 libraries
run11() { LD_LIBRARY_PATH="$LIBS:$LD_LIBRARY_PATH" "$@"; }
echo "ldd csrmm2_bench:"
run11 ldd /tmp/gespmm_xe/csrmm2_bench
run11 ldd /tmp/gespmm_xe/csrmm2_bench | grep -q "not found" && { echo "XE: unresolved libraries"; rm -rf /tmp/gespmm_xe; exit 4; }

# ---- 3. peak FMA on this GPU (fma_peak links cudart statically)
if [ ! -s "$OUT/fma.csv" ]; then
  /tmp/gespmm_xe/fma_peak > "$OUT/fma.csv" || echo "fma_peak failed"
fi
cat "$OUT/fma.csv"

# ---- 4. matrices
nfail=0
while read -r m; do
  [ -n "$m" ] || continue
  n=$(basename "$m" .csrbin)
  c="$OUT/csrmm2_$n.csv"
  g="$OUT/gpu_$n.csv"
  if [ -f "$c.done" ] && [ -f "$g.done" ]; then echo "skip $n (done)"; continue; fi
  echo "$(date -Is) $n"
  if [ ! -f "$c.done" ]; then
    if run11 /tmp/gespmm_xe/csrmm2_bench --matrix "$m" --N "$NS" --device-name "$DEV" --out "$c"; then touch "$c.done"
    else echo "csrmm2 $n failed"; nfail=$((nfail + 1)); fi
  fi
  if [ ! -f "$g.done" ]; then
    "$BENCH" --matrix "$m" --N "$NS" --variants cusparse,legacy,paper --timing warm --exp "XE_$DEV" --device-name "$DEV" --out "$g" \
      || { echo "bench_gpu $n failed"; nfail=$((nfail + 1)); }
  fi
done < "$MAN"

rm -rf /tmp/gespmm_xe
echo "$(date -Is) XE DONE DEV=$DEV failed_steps=$nfail"
echo "failed_steps=$nfail" > "$OUT/DONE"
