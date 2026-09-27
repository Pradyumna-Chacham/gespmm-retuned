#!/usr/bin/env bash
# Rebuild the dataset index from every .csrbin under $GESPMM_DATA:
#   $GESPMM_DATA/datasets.csv   features of every matrix (also copied to results/datasets.csv)
#   $GESPMM_DATA/manifest.txt   one absolute path per line; Slurm array task i runs line i+1
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
BIN="$REPO/${BUILD_DIR:-build-arc}"

shopt -s nullglob
files=("$DATA"/gnn/*.csrbin "$DATA"/snap/*.csrbin "$DATA"/synth/*.csrbin)
[ ${#files[@]} -gt 0 ] || { echo "no .csrbin files under $DATA"; exit 1; }
printf '%s\n' "${files[@]}" > "$DATA/manifest.txt"
"$BIN/features" "${files[@]}" > "$DATA/datasets.csv"
mkdir -p "$REPO/results"
cp "$DATA/datasets.csv" "$REPO/results/datasets.csv"
echo "indexed ${#files[@]} matrices -> $DATA/datasets.csv, $DATA/manifest.txt"
