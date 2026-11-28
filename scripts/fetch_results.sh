#!/usr/bin/env bash
# Download the Parquet results from a GitHub release, verify them and unpack into results/parquet/.
#   bash scripts/fetch_results.sh https://github.com/<owner>/<repo>/releases/download/<tag>
#   GESPMM_RELEASE_URL=https://github.com/<owner>/<repo>/releases/download/<tag> bash scripts/fetch_results.sh [--force]
# The release holds results-parquet.tar and results-parquet.tar.sha256 (made by scripts/data/to_parquet.py --tar). The
# tarball's own checksum is checked after the download and the SHA256SUMS packed inside it after unpacking. ana/load.py
# reads results/parquet/ when it exists (GESPMM_PARQUET=0 forces the CSVs). Needs curl, tar and sha256sum or shasum.
set -euo pipefail

FORCE=0
URL="${GESPMM_RELEASE_URL:-}"
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) URL="$a" ;;
  esac
done
[ -n "$URL" ] || { echo "usage: $0 <release download URL> [--force]   (or set GESPMM_RELEASE_URL)" >&2; exit 2; }
URL="${URL%/}"

cd "$(dirname "$0")/.."
DEST=results/parquet
if [ -e "$DEST" ] && [ "$FORCE" != 1 ]; then
  echo "$DEST exists; remove it or pass --force" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then SHA() { sha256sum -c "$@"; }; else SHA() { shasum -a 256 -c "$@"; }; fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/gespmm-fetch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "downloading $URL/results-parquet.tar"
curl -fsSL --retry 3 -o "$TMP/results-parquet.tar" "$URL/results-parquet.tar"
curl -fsSL --retry 3 -o "$TMP/results-parquet.tar.sha256" "$URL/results-parquet.tar.sha256"
(cd "$TMP" && SHA results-parquet.tar.sha256)

mkdir "$TMP/unpacked"
tar -xf "$TMP/results-parquet.tar" -C "$TMP/unpacked"
(cd "$TMP/unpacked" && SHA --quiet SHA256SUMS)

rm -rf "$DEST"
mkdir -p results
mv "$TMP/unpacked" "$DEST"
echo "unpacked into $DEST ($(find "$DEST" -name '*.parquet' | wc -l | tr -d ' ') parquet files)"
