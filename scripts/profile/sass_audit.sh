#!/usr/bin/env bash
# SASS unroll audit (D-182's method applied to our own kernels): for every kernel in a binary and every architecture
# it was compiled for, count global loads (LDG*), all instructions and branches in the SASS, so a kernel whose loop
# nvcc failed to unroll on one architecture (fewer loads in flight than on the others) stands out.
#   bash scripts/profile/sass_audit.sh [BINARY] [OUT_CSV]       (run inside a Slurm job: cuobjdump on a large binary)
# Defaults: build-arc/bench_gpu -> results/raw/SASS_AUDIT/sass_counts.csv
# Columns: arch,function,ldg,ldg128,instr,bra   (function = the mangled kernel name)
set -euo pipefail
BIN="${1:-build-arc/bench_gpu}"
OUT="${2:-results/raw/SASS_AUDIT/sass_counts.csv}"
mkdir -p "$(dirname "$OUT")"
echo "arch,function,ldg,ldg128,instr,bra" > "$OUT"
for arch in $(cuobjdump --list-elf "$BIN" | grep -oE "sm_[0-9]+" | sort -u); do
  cuobjdump -sass -arch "$arch" "$BIN" | awk -v a="$arch" '
    /Function : / { if (f != "") print a "," f "," l "," l128 "," n "," b; f = $3; l = 0; l128 = 0; n = 0; b = 0; next }
    /\/\*[0-9a-f]{4}\*\// { n++ ; if ($0 ~ /LDG/) { l++; if ($0 ~ /\.128/) l128++ } ; if ($0 ~ / BRA /) b++ }
    END { if (f != "") print a "," f "," l "," l128 "," n "," b }' >> "$OUT"
  echo "$arch done"
done
wc -l "$OUT"
