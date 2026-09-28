#!/usr/bin/env bash
# Configure + build on ARC with the project's settings (run from anywhere, login node is fine):
#   bash scripts/arc/build.sh [extra cmake args]
# - CUDA 12.9 (nvhpc/25.5), all five GPU archs
# - CPU kernels for Zen 4/5 (-march=znver4; gcc 12 has no znver5), MKL from the conda env
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env_arc.sh >/dev/null 2>&1
cmake -S . -B build-arc -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 "$@" | grep -E "MKL|GPU targets|Error" || true
cmake --build build-arc -j "$(nproc)"
echo "built: $(ls build-arc | grep -E '^(bench_|test_|gen_|mtx2|features)' | tr '\n' ' ')"
