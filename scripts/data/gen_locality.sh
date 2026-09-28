#!/usr/bin/env bash
# X14 inputs: every matrix of scripts/sets/locality15.txt relabeled three ways (random, degree,
# RCM; include/relabel.hpp) into $GESPMM_DATA/locality/<name>@<order>.csrbin, plus their features in
# results/datasets_locality.csv (originals included, for pairing). Kept out of manifest.txt and
# datasets.csv, so the main experiments never see them. Run once, before the break:
#   sbatch -p normal -N1 -t 01:00:00 -o logs/locality_%j.out --wrap "bash scripts/data/gen_locality.sh"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
BIN="$REPO/${BUILD_DIR:-build-arc}"
OUT="$DATA/locality"
mkdir -p "$OUT"
files=()
while read -r m; do
  [[ -z "$m" || "$m" == \#* ]] && continue
  src=$(ls "$DATA"/*/"$m.csrbin" 2>/dev/null | grep -v "/locality/" | head -1)
  [ -n "$src" ] || { echo "missing: $m"; exit 1; }
  if [ ! -s "$OUT/$m@rcm.csrbin" ]; then "$BIN/relabel" "$src" "$OUT"; fi
  files+=("$src" "$OUT/$m@random.csrbin" "$OUT/$m@degree.csrbin" "$OUT/$m@rcm.csrbin")
done < "$REPO/scripts/sets/locality15.txt"
printf '%s\n' "${files[@]}" > "$DATA/manifest_locality.txt"
"$BIN/features" "${files[@]}" > "$REPO/results/datasets_locality.csv"
echo "$((${#files[@]})) matrices -> $DATA/manifest_locality.txt, results/datasets_locality.csv ($(du -sh "$OUT" | cut -f1))"
