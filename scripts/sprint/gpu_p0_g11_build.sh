#!/usr/bin/env bash
# GPU part, P0, G11 (docs/review/GPU.md): can the other research SpMM libraries be built for Ada and Blackwell?
# Clones dgSPARSE-Library (the GE-SpMM authors' follow-up) and Sputnik (Gale et al.) into ~/gespmm-ext/ and tries
# to build each for sm_89 + sm_120 with CUDA 12.9, inside a Slurm job (no builds on the login node).
#   bash scripts/sprint/gpu_p0_g11_build.sh      (ARC login node; submits only)
# Output: logs/g11build_<job>.out and ~/gespmm-ext/<lib>/build.log; results/raw/G11/build_status.txt
# This is a feasibility step: integration into the benchmark is specced after it reports.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
j=$(sbatch --parsable -J gespmm-G11b -p rtx5060ti16g -N 1 --exclusive -t 01:00:00 -o logs/g11build_%j.out --wrap '
set -uo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
EXT=$HOME/gespmm-ext; OUT=$(pwd)/results/raw/G11; mkdir -p $EXT $OUT
: > $OUT/build_status.txt
clone() { [ -d "$EXT/$1/.git" ] || git clone -q --depth 1 "$2" "$EXT/$1"; (cd "$EXT/$1" && echo "$1 $(git rev-parse --short HEAD)") >> $OUT/build_status.txt; }
clone dgsparse https://github.com/dgSPARSE/dgSPARSE-Library.git
clone sputnik https://github.com/google-research/sputnik.git

# dgSPARSE has no CMake build: its C library is src/ge-spmm/Makefile (libgespmm.a, GE-SpMM v2 kernels by the same authors:
# rowcaching / parreduce / seqreduce, API in gespmm_v2.h), hard-coded to sm_70..86. Rebuild it for sm_89 + sm_120.
GENC="-gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120"
if [ -e $EXT/dgsparse/src/ge-spmm/libgespmm.a ]; then echo "dgsparse libgespmm.a BUILD OK (kept)" >> $OUT/build_status.txt
elif ( cd $EXT/dgsparse/src/ge-spmm && make clean > ../../build.log 2>&1;
       make NVCC_FLAGS="-O3 -std=c++17 -Xcompiler -fPIC $GENC" >> ../../build.log 2>&1 && ls -l libgespmm.a >> ../../build.log ); then
  echo "dgsparse libgespmm.a BUILD OK" >> $OUT/build_status.txt
else echo "dgsparse libgespmm.a BUILD FAILED (see $EXT/dgsparse/build.log)" >> $OUT/build_status.txt; fi

# Sputnik: CMake, needs glog (not on ARC): a tiny conda-forge prefix in ~/gespmm-ext/deps provides it.
source $HOME/miniforge3/etc/profile.d/conda.sh
[ -e $EXT/deps/include/glog/logging.h ] || CONDA_PKGS_DIRS=/tmp/$USER/conda-pkgs conda create -y -q -p $EXT/deps -c conda-forge --override-channels glog=0.6 > $EXT/deps_create.log 2>&1
export CPATH=$EXT/deps/include${CPATH:+:$CPATH} LIBRARY_PATH=$EXT/deps/lib${LIBRARY_PATH:+:$LIBRARY_PATH}   # FindCUDA does not pass GLOG_INCLUDE_DIR to .cu.cc compiles
( cd $EXT/sputnik && rm -rf build && mkdir build && cd build &&
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHS="89;120" -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF \
    -DGLOG_ROOT_DIR=$EXT/deps -DCMAKE_PREFIX_PATH=$EXT/deps > ../build.log 2>&1 &&
  make -j16 >> ../build.log 2>&1 ) && echo "sputnik BUILD OK" >> $OUT/build_status.txt || echo "sputnik BUILD FAILED (see $EXT/sputnik/build.log)" >> $OUT/build_status.txt

for l in dgsparse sputnik; do echo "== $l: last 15 lines of build.log"; tail -15 $EXT/$l/build.log; find $EXT/$l -name "*.so" -o -name "*.a" 2>/dev/null | head; done
cat $OUT/build_status.txt')
echo "G11 build ${j%%;*}"
