#!/usr/bin/env bash
# Resolve a matrix list (default: profile_set.txt) into absolute paths under $GESPMM_DATA.
#   bash scripts/profile/make_manifest.sh [list.txt] [out.txt]
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
LIST="${1:-scripts/profile/profile_set.txt}"
OUT="${2:-$DATA/manifest_profile.txt}"
: > "$OUT"
missing=0
while read -r m; do
  [[ -z "$m" || "$m" == \#* ]] && continue
  if [ -s "$DATA/$m.csrbin" ]; then echo "$DATA/$m.csrbin" >> "$OUT"; else echo "missing: $m"; missing=$((missing + 1)); fi
done < "$LIST"
echo "$(wc -l < "$OUT") matrices -> $OUT ($missing missing)"
[ "$missing" -eq 0 ]
