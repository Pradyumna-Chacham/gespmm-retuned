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
clone() { [ -d "$EXT/$1/.git" ] || git clone --depth 1 "$2" "$EXT/$1"; (cd "$EXT/$1" && echo "$1 $(git rev-parse --short HEAD)") >> $OUT/build_status.txt; }
clone dgsparse https://github.com/dgSPARSE/dgSPARSE-Library.git
clone sputnik https://github.com/google-research/sputnik.git

# dgSPARSE: CMake project; build its C++/CUDA library only
( cd $EXT/dgsparse && rm -rf build && mkdir build && cd build &&
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89;120" > ../build.log 2>&1 &&
  make -j16 >> ../build.log 2>&1 ) && echo "dgsparse BUILD OK" >> $OUT/build_status.txt || echo "dgsparse BUILD FAILED (see $EXT/dgsparse/build.log)" >> $OUT/build_status.txt

# Sputnik: CMake, CUDA_ARCHS is its own option
( cd $EXT/sputnik && rm -rf build && mkdir build && cd build &&
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCHS="89;120" -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF > ../build.log 2>&1 &&
  make -j16 >> ../build.log 2>&1 ) && echo "sputnik BUILD OK" >> $OUT/build_status.txt || echo "sputnik BUILD FAILED (see $EXT/sputnik/build.log)" >> $OUT/build_status.txt

for l in dgsparse sputnik; do echo "== $l: last 15 lines of build.log"; tail -15 $EXT/$l/build.log; find $EXT/$l/build -name "*.so" -o -name "*.a" 2>/dev/null | head; done
cat $OUT/build_status.txt')
echo "G11 build ${j%%;*}"
