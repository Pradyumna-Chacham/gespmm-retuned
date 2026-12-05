#!/usr/bin/env bash
# Download every measurement of the project (one Parquet file from a GitHub release), verify it and unpack it into
# results/raw and results/archive, where the analysis scripts read it.
#   bash scripts/fetch_results.sh https://github.com/<owner>/<repo>/releases/download/<tag> [--force] [--prefix P]
#   GESPMM_RELEASE_URL=https://github.com/<owner>/<repo>/releases/download/<tag> bash scripts/fetch_results.sh
# The release holds gespmm-results.parquet and gespmm-results.parquet.sha256 (made by
# scripts/data/results_parquet.py pack). The file's checksum is checked after the download and every stored file's
# SHA-256 while unpacking. --prefix unpacks only matching paths (e.g. results/raw/H1/); --force overwrites differing
# local files. Needs curl, Python with pyarrow (the conda env) and sha256sum or shasum.
set -euo pipefail

URL="${GESPMM_RELEASE_URL:-}"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --force) EXTRA+=(--force) ;;
    --prefix) EXTRA+=(--prefix "$2"); shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) URL="$1" ;;
  esac
  shift
done
[ -n "$URL" ] || { echo "usage: $0 <release download URL> [--force] [--prefix P]   (or set GESPMM_RELEASE_URL)" >&2; exit 2; }
URL="${URL%/}"

cd "$(dirname "$0")/.."
if command -v sha256sum >/dev/null 2>&1; then SHA() { sha256sum -c "$@"; }; else SHA() { shasum -a 256 -c "$@"; }; fi
PY="${PYTHON:-python3}"; [ -x .venv/bin/python ] && PY=.venv/bin/python

mkdir -p dist
F=gespmm-results.parquet
echo "downloading $URL/$F"
curl -fSL --retry 3 -o "dist/$F" "$URL/$F"
curl -fsSL --retry 3 -o "dist/$F.sha256" "$URL/$F.sha256"
(cd dist && SHA "$F.sha256")
"$PY" scripts/data/results_parquet.py unpack "dist/$F" ${EXTRA[@]+"${EXTRA[@]}"}
