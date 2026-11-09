#!/usr/bin/env bash
# Generate the 51 synthetic matrices of the study into $GESPMM_DATA/synth and re-index.
# Idempotent: existing files are skipped. Deterministic: same files every run (seed 1).
#
#   grid_d{4..128}_cov{0,0.5,1,2,4}  30  M=K=2^18; CoV 0 = regular, else lognormal   (H1-H4)
#   grid_d{4..128}_cov{8,16}         12  the same grid, heavier tails (nov2026, scripts/sets/grid_hi12.txt);
#                                        at d >= 64 the longest rows clamp to K, so the realized CoV is below nominal
#   paper_er_m{14,16,18}_d10          3  Erdos-Renyi at the paper's 16K/65K/262K rows   (Tables V/VI)
#   rmat_m18_d{4,16,64}               3  Graph500 R-MAT, realistic power law            (selector test set)
#   size_m{14,16,20}_d16_cov1         3  problem-size sweep; m18 is grid_d16_cov1       (scaling plot)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${GESPMM_DATA:-$HOME/gespmm-data}"
BIN="$REPO/${BUILD_DIR:-build-arc}"
OUT="$DATA/synth"
[ -x "$BIN/gen_synth" ] || { echo "build gen_synth into $BIN first"; exit 1; }
mkdir -p "$OUT"

fails=0
gen() {  # name, then gen_synth arguments
  local name="$1"; shift
  if [ -s "$OUT/$name.csrbin" ]; then echo "skip $name"; return; fi
  if "$BIN/gen_synth" "$@" --seed 1 --out "$OUT/$name.csrbin.part" >/dev/null &&
     mv "$OUT/$name.csrbin.part" "$OUT/$name.csrbin"; then
    echo "ok   $name"
  else
    echo "FAIL $name"; rm -f "$OUT/$name.csrbin.part"; fails=$((fails + 1))
  fi
}

M18=262144
for d in 4 8 16 32 64 128; do
  gen "grid_d${d}_cov0" --rows $M18 --deg $d --dist regular
  for c in 0.5 1 2 4 8 16; do
    gen "grid_d${d}_cov${c}" --rows $M18 --deg $d --dist lognormal --cov $c
  done
done
for m in 14 16 18; do gen "paper_er_m${m}_d10" --rows $((1 << m)) --deg 10 --dist er; done
for d in 4 16 64; do gen "rmat_m18_d${d}" --rows $M18 --deg $d --dist rmat; done
for m in 14 16 20; do gen "size_m${m}_d16_cov1" --rows $((1 << m)) --deg 16 --dist lognormal --cov 1; done

echo "== $(ls "$OUT"/*.csrbin 2>/dev/null | wc -l) synthetic matrices, $fails failed"
bash "$REPO/scripts/data/index_datasets.sh"
du -sh "$OUT"; quota -s 2>/dev/null | tail -1
exit $((fails > 0))
