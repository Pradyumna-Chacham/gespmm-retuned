#!/usr/bin/env bash
# Download the paper's 64 SNAP graphs (SuiteSparse) + Cora/Citeseer/Pubmed, convert each to
# .csrbin, delete the raw files immediately (40 GB quota), and write datasets.csv.
# Idempotent: graphs that already have a .csrbin are skipped, so re-running resumes.
#
#   bash scripts/data/fetch_datasets.sh [name ...]      # default: everything
# Env: GESPMM_DATA (default ~/gespmm-data), BUILD_DIR (default build-arc), JOBS (default 4)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
BIN="$REPO/${BUILD_DIR:-build-arc}"
JOBS="${JOBS:-4}"
[ -x "$BIN/mtx2csr" ] && [ -x "$BIN/features" ] || { echo "build mtx2csr/features into $BIN first"; exit 1; }
mkdir -p "$DATA/snap" "$DATA/gnn" "$DATA/tmp"

# The 64 active entries of ge-spmm's data/download_SNAP.sh (Friendster/Orkut/twitter7 are
# commented out there: out of memory on the paper's GPUs).
SNAP=(soc-Epinions1 soc-LiveJournal1 soc-Slashdot0811 soc-Slashdot0902 wiki-Vote email-EuAll
  email-Enron wiki-Talk cit-HepPh cit-HepTh cit-Patents ca-AstroPh ca-CondMat ca-GrQc ca-HepPh
  ca-HepTh web-BerkStan web-Google web-NotreDame web-Stanford amazon0302 amazon0312 amazon0505
  amazon0601 p2p-Gnutella04 p2p-Gnutella05 p2p-Gnutella06 p2p-Gnutella08 p2p-Gnutella09
  p2p-Gnutella24 p2p-Gnutella25 p2p-Gnutella30 p2p-Gnutella31 roadNet-CA roadNet-PA roadNet-TX
  as-735 as-Skitter as-caida Oregon-1 Oregon-2 soc-sign-epinions soc-sign-Slashdot081106
  soc-sign-Slashdot090216 soc-sign-Slashdot090221 CollegeMsg com-Amazon com-DBLP com-LiveJournal
  com-Youtube email-Eu-core email-Eu-core-temporal higgs-twitter loc-Brightkite loc-Gowalla
  soc-sign-bitcoin-alpha soc-sign-bitcoin-otc sx-askubuntu sx-mathoverflow sx-stackoverflow
  sx-superuser wiki-RfA wiki-talk-temporal wiki-topcats)
GNN=(cora citeseer pubmed)

fetch_snap() {  # $1 = name
  local n="$1" out="$DATA/snap/$1.csrbin" tmp="$DATA/tmp/$1"
  [ -s "$out" ] && { echo "skip $n"; return 0; }
  mkdir -p "$tmp"
  if curl -fsSL --retry 3 -o "$tmp/$n.tar.gz" "https://sparse.tamu.edu/MM/SNAP/$n.tar.gz" &&
     tar -xzf "$tmp/$n.tar.gz" -C "$tmp" "$n/$n.mtx" &&   # the default matrix of the item
     "$BIN/mtx2csr" "$tmp/$n/$n.mtx" "$out.part" >/dev/null &&
     mv "$out.part" "$out"; then
    echo "ok   $n"
  else
    echo "FAIL $n"; rm -f "$out.part"
  fi
  rm -rf "$tmp"
}

fetch_gnn() {  # $1 = name; files ship with the reference repo (MIT)
  local n="$1" out="$DATA/gnn/$1.csrbin" tmp="$DATA/tmp/$1"
  [ -s "$out" ] && { echo "skip $n"; return 0; }
  mkdir -p "$tmp"
  if curl -fsSL --retry 3 -o "$tmp/$n.mtx" \
       "https://raw.githubusercontent.com/hgyhungry/ge-spmm/master/data/misc/$n.mtx" &&
     "$BIN/mtx2csr" "$tmp/$n.mtx" "$out" >/dev/null; then
    echo "ok   $n"
  else
    echo "FAIL $n"; rm -f "$out"
  fi
  rm -rf "$tmp"
}
export -f fetch_snap fetch_gnn
export DATA BIN

if [ $# -gt 0 ]; then names=("$@"); else names=("${GNN[@]}" "${SNAP[@]}"); fi
for n in "${names[@]}"; do
  if [[ " ${GNN[*]} " == *" $n "* ]]; then echo "fetch_gnn $n"; else echo "fetch_snap $n"; fi
done | xargs -P "$JOBS" -I{} bash -c '{}' | tee "$DATA/fetch.log"

rmdir "$DATA/tmp" 2>/dev/null
echo "== summary: $(grep -c '^ok' "$DATA/fetch.log") converted, $(grep -c '^skip' "$DATA/fetch.log") skipped, $(grep -c '^FAIL' "$DATA/fetch.log") failed"
grep '^FAIL' "$DATA/fetch.log"

"$BIN/features" "$DATA"/gnn/*.csrbin "$DATA"/snap/*.csrbin > "$DATA/datasets.csv"
mkdir -p "$REPO/results" && cp "$DATA/datasets.csv" "$REPO/results/datasets.csv"
echo "wrote $DATA/datasets.csv ($(($(wc -l < "$DATA/datasets.csv") - 1)) matrices)"
du -sh "$DATA"; quota -s 2>/dev/null | tail -1
