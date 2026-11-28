#!/usr/bin/env bash
# Build AMD AOCL-Sparse and the AOCL libraries it needs from GitHub source (no prebuilt AMD tarballs: they need a
# licence click-through). Meant to run inside a Slurm job (scripts/sprint/cpu_p0.sh aocl-build), not on the login node.
#   bash scripts/arc/build_aocl.sh
# Env overrides: AOCL_VERSION (default 6.0.0, the release tag of all four repositories), AOCL_SRC ($HOME/aocl-src),
#   JOBS (default nproc). Installs into $HOME/aocl/<version>:
#     <prefix>/utils     AOCL-Utils  (github.com/amd/aocl-utils)
#     <prefix>/blis      AOCL-BLAS   (github.com/amd/blis, OpenMP build, CBLAS)
#     <prefix>/libflame  AOCL-LAPACK (github.com/amd/libflame)
#     <prefix>/{include,lib}  AOCL-Sparse (github.com/amd/aocl-sparse), OpenMP (SUPPORT_OMP) with GNU libgomp
# AOCL-Sparse finds the three dependencies through AOCL_ROOT=<prefix> (its cmake/Dependencies.cmake looks in
# $AOCL_ROOT/{utils,blis,libflame}). Idempotent: a dependency with an install marker <prefix>/.done-<name> is skipped.
set -euo pipefail
VER="${AOCL_VERSION:-6.0.0}"
SRC="${AOCL_SRC:-$HOME/aocl-src}"
PREFIX="$HOME/aocl/$VER"
JOBS="${JOBS:-$(nproc)}"
source "$(dirname "$0")/../env_arc.sh" >/dev/null 2>&1 || true
mkdir -p "$SRC" "$PREFIX"

fetch() {  # fetch NAME REPO: shallow checkout of tag $VER into $SRC/NAME-$VER
  local d="$SRC/$1-$VER"
  [ -d "$d/.git" ] || git clone --depth 1 --branch "$VER" "https://github.com/amd/$2.git" "$d"
}
done_marker() { [ -f "$PREFIX/.done-$1" ]; }

if ! done_marker utils; then
  fetch utils aocl-utils
  cmake -S "$SRC/utils-$VER" -B "$SRC/utils-$VER/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX/utils" \
    -DCMAKE_INSTALL_LIBDIR=lib -DAU_BUILD_TESTS=OFF -DAU_BUILD_EXAMPLES=OFF -DAU_BUILD_DOCS=OFF
  cmake --build "$SRC/utils-$VER/build" -j "$JOBS" --target install
  touch "$PREFIX/.done-utils"
fi
# aocl-sparse looks only in <root>/utils/lib: a lib64-only install (first 6.0.0 build) gets a lib -> lib64 link
[ -e "$PREFIX/utils/lib" ] || ln -s lib64 "$PREFIX/utils/lib"
UTILS_LIBDIR=lib

if ! done_marker blis; then
  fetch blis blis
  (cd "$SRC/blis-$VER" && ./configure --prefix="$PREFIX/blis" --enable-threading=openmp --enable-cblas \
     --enable-shared CC=gcc amdzen && make -j "$JOBS" && make install)
  touch "$PREFIX/.done-blis"
fi

if ! done_marker libflame; then
  # libflame 6.x has no autotools configure: CMake (BUILD.md), linked against the BLIS and Utils built above
  fetch libflame libflame
  cmake -S "$SRC/libflame-$VER" -B "$SRC/libflame-$VER/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc \
    -DCMAKE_INSTALL_PREFIX="$PREFIX/libflame" -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_AMD_FLAGS=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_EXT_BLAS_LIBRARY_DEPENDENCY_PATH="$PREFIX/blis/lib" -DEXT_BLAS_LIBNAME=libblis-mt.so \
    -DBLAS_HEADER_PATH="$PREFIX/blis/include/blis" \
    -DLIBAOCLUTILS_LIBRARY_PATH="$PREFIX/utils/$UTILS_LIBDIR/libaoclutils.so" -DLIBAOCLUTILS_INCLUDE_PATH="$PREFIX/utils/include"
  cmake --build "$SRC/libflame-$VER/build" -j "$JOBS" --target install
  touch "$PREFIX/.done-libflame"
fi

if ! done_marker sparse; then
  fetch sparse aocl-sparse
  AOCL_ROOT="$PREFIX" cmake -S "$SRC/sparse-$VER" -B "$SRC/sparse-$VER/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DSUPPORT_OMP=ON -DBUILD_SHARED_LIBS=ON -DBUILD_CLIENTS_SAMPLES=OFF \
    -DBUILD_UNIT_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_DOCS=OFF -DUSE_AVX512=ON \
    -DCMAKE_CXX_FLAGS="-O3 -march=znver4" -DCMAKE_C_FLAGS="-O3 -march=znver4"
  cmake --build "$SRC/sparse-$VER/build" -j "$JOBS" --target install
  touch "$PREFIX/.done-sparse"
fi

echo "AOCL-Sparse $VER installed in $PREFIX"
ls "$PREFIX"/lib/libaoclsparse* "$PREFIX"/include/aoclsparse.h
echo "dependency libraries:"
ls "$PREFIX"/utils/lib*/libaoclutils* "$PREFIX"/blis/lib/libblis* "$PREFIX"/libflame/lib/libflame* 2>/dev/null || true
