#!/usr/bin/env bash
#SBATCH -J gespmm-chk-data
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -o logs/chk_data_%j.out
# Reproduction check, step 1: build the data tools in node-local space, fetch or generate the 16 check
# matrices into $GESPMM_DATA (existing files are kept) and write $RUN/manifest.txt (absolute .csrbin paths).
# Normally submitted by scripts/reproduce/run_check.sh, which sets RUN. Compute nodes have internet.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
: "${RUN:?RUN must be set (use scripts/reproduce/run_check.sh)}"
mkdir -p "$RUN"
set +eu; source scripts/env_arc.sh >/dev/null 2>&1; set -eu
echo "$(date -Is) $(hostname) data step, RUN=$RUN"

B="${TMPDIR:-/tmp}/gespmm_check_${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$B"' EXIT
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DGESPMM_CPU_MARCH=znver4 -DGESPMM_ENABLE_CUDA=OFF >/dev/null
cmake --build "$B" -j "$(nproc)" --target mtx2csr gen_synth

DATA="$GESPMM_DATA"
mkdir -p "$DATA/snap" "$DATA/gnn" "$DATA/synth"
export OMP_NUM_THREADS=2   # mtx2csr sorts rows in parallel

# Same sources and conversion as scripts/data/fetch_datasets.sh, restricted to the check set. The dataset
# index (datasets.csv, manifest.txt) is left alone, so nothing under the repository changes.
fetch_gnn() {
  local n="$1" out="$DATA/gnn/$1.csrbin" tmp
  [ -s "$out" ] && { echo "skip $n"; return 0; }
  tmp="$(mktemp -d "$B/dl.XXXXXX")"
  curl -fsSL --retry 3 -o "$tmp/$n.mtx" "https://raw.githubusercontent.com/hgyhungry/ge-spmm/master/data/misc/$n.mtx"
  "$B/mtx2csr" "$tmp/$n.mtx" "$out.part" >/dev/null && mv "$out.part" "$out"
  rm -rf "$tmp"; echo "ok   $n"
}
fetch_snap() {
  local n="$1" out="$DATA/snap/$1.csrbin" tmp
  [ -s "$out" ] && { echo "skip $n"; return 0; }
  tmp="$(mktemp -d "$B/dl.XXXXXX")"
  curl -fsSL --retry 3 -o "$tmp/$n.tar.gz" "https://sparse.tamu.edu/MM/SNAP/$n.tar.gz"
  tar -xzf "$tmp/$n.tar.gz" -C "$tmp" "$n/$n.mtx"
  "$B/mtx2csr" "$tmp/$n/$n.mtx" "$out.part" >/dev/null && mv "$out.part" "$out"
  rm -rf "$tmp"; echo "ok   $n"
}
# Same arguments and seed as scripts/data/gen_synth_set.sh, so the files are identical to ours.
gen_rmat() {  # name, degree
  local out="$DATA/synth/$1.csrbin"
  [ -s "$out" ] && { echo "skip $1"; return 0; }
  "$B/gen_synth" --rows 262144 --deg "$2" --dist rmat --seed 1 --out "$out.part" >/dev/null && mv "$out.part" "$out"
  echo "ok   $1"
}

: > "$RUN/manifest.txt.part"
while read -r m; do
  [ -n "$m" ] || continue
  case "$m" in
    cora|citeseer|pubmed) fetch_gnn "$m"; echo "$DATA/gnn/$m.csrbin" >> "$RUN/manifest.txt.part" ;;
    rmat_m18_d4)          gen_rmat "$m" 4;  echo "$DATA/synth/$m.csrbin" >> "$RUN/manifest.txt.part" ;;
    rmat_m18_d16)         gen_rmat "$m" 16; echo "$DATA/synth/$m.csrbin" >> "$RUN/manifest.txt.part" ;;
    *)                    fetch_snap "$m"; echo "$DATA/snap/$m.csrbin" >> "$RUN/manifest.txt.part" ;;
  esac
done < scripts/reproduce/matrices.txt
mv "$RUN/manifest.txt.part" "$RUN/manifest.txt"
echo "manifest: $(wc -l < "$RUN/manifest.txt") matrices"
touch "$RUN/DONE_data"
echo "$(date -Is) done"
