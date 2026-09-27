#!/usr/bin/env bash
# Check every metric in metrics.txt on this GPU by profiling a tiny run and confirming each metric
# comes back with a value (names differ across architectures; `ncu --query-metrics` omits launch
# statistics, so real output is the only reliable check). Run on a GPU node from the repo root:
#   srun -p rtx5060ti16g -N1 -t 00:10:00 bash scripts/profile/check_metrics.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/env_arc.sh >/dev/null 2>&1
TMP="$(mktemp -d)"
LIST="$(grep -vE '^\s*(#|$)' scripts/profile/metrics.txt | paste -sd, -)"
ncu --profile-from-start off --metrics "$LIST" --nvtx --print-nvtx-rename kernel -o "$TMP/probe" \
    ./build-arc/bench_gpu --matrix "$HOME/gespmm-data/gnn/cora.csrbin" --N 64 \
    --variants crc_cf2_rpb8,legacy2,cusparse_default --profile --exp metriccheck --out "$TMP/bench.csv" \
    >"$TMP/log" 2>&1 || { echo "ncu failed:"; tail -20 "$TMP/log"; exit 1; }
ncu --import "$TMP/probe.ncu-rep" --print-nvtx-rename kernel --csv --page raw > "$TMP/probe.csv"
python3 - "$TMP/probe.csv" scripts/profile/metrics.txt <<'EOF'
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
hdr, data = rows[0], rows[2:]          # row 1 holds units
want = [l.strip() for l in open(sys.argv[2]) if l.strip() and not l.lstrip().startswith("#")]
bad = 0
for m in want:
    if m not in hdr:
        print("NOT IN OUTPUT:", m); bad += 1; continue
    vals = [r[hdr.index(m)] for r in data]
    if any(v.strip() in ("", "n/a") for v in vals):
        print("EMPTY:", m, vals); bad += 1
names = sorted({r[hdr.index("Kernel Name")].split("/")[0] for r in data})
print(f"{len(want)} metrics, {bad} problems; {len(data)} kernel rows from ranges {names}")
sys.exit(1 if bad else 0)
EOF
rc=$?
rm -rf "$TMP"
exit $rc
