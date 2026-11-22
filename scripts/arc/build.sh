#!/usr/bin/env bash
# Configure + build on ARC with the project's settings (run from anywhere, login node is fine):
#   bash scripts/arc/build.sh [extra cmake args]
#   BUILD_DIR=build-arc-seltrain bash scripts/arc/build.sh -DGESPMM_SELECTOR_DIR=...   (another build tree)
# - CUDA 12.9 (nvhpc/25.5), all five GPU archs
# - CPU kernels for Zen 4/5 (-march=znver4; gcc 12 has no znver5), MKL from the conda env
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env_arc.sh >/dev/null 2>&1
B="${BUILD_DIR:-build-arc}"
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 "$@" 2>&1 | grep -E "MKL|GPU targets|Selector|dgSPARSE|Sputnik|Error" || true
cmake --build "$B" -j "$(nproc)"
echo "built in $B ($(sed -n 's/.*"\(.*\)".*/\1/p' "$B"/generated/git_version.h 2>/dev/null)): $(ls "$B" | grep -E '^(bench_|test_|gen_|mtx2|features)' | tr '\n' ' ')"
