#!/usr/bin/env bash
# Offline test of the perf-gate comparison (no GPU, no Slurm): synthetic baseline and runs, expected exit codes.
#   bash scripts/perf_gate_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
T="$(mktemp -d "${TMPDIR:-/tmp}/perf_gate_test.XXXXXX")"
trap 'rm -rf "$T"' EXIT
MATS="mA mB mC mD mE mF"
NSL="16 128 512"
# gen DIR AUTO_FACTOR [CELL_FACTOR_FOR_mC_N128] [DROP_CELL] [BAD_ROW]
gen() {
  local dir=$1 f=$2 spike=${3:-1} drop=${4:-} bad=${5:-}
  mkdir -p "$dir"
  python3 - "$dir" "$f" "$spike" "$drop" "$bad" "$MATS" "$NSL" <<'PY'
import sys
d, f, spike, drop, bad, mats, ns = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6].split(), sys.argv[7].split()
hdr = "ts,host,device,matrix,N,time_ms_med,status,correct,run_id,git_commit,variant,timing_mode"
for i, m in enumerate(mats):
    rows = [hdr]
    for n in ns:
        base = 0.02 * (i + 1) * int(n) / 16
        a = base * f * (spike if (m == "mC" and n == "128") else 1)
        if drop != f"{m}:{n}":
            ok = "ok" if bad != f"{m}:{n}" else "error"
            rows.append(f"t,h,GPU,{m},{n},{a:.6f},{ok},1,r,abc,auto,warm")
        rows.append(f"t,h,GPU,{m},{n},{a*0.7:.6f},ok,1,r,abc,auto,cold")
        rows.append(f"t,h,GPU,{m},{n},{base*1.5:.6f},ok,1,r,abc,cusparse_default,warm")
        rows.append(f"t,h,GPU,{m},{n},{base*9:.6f},ok,1,r,abc,crc_cf1_rpb8_v1_ldg1_sw0,warm")
    open(f"{d}/gpu_{m}.csv", "w").write("\n".join(rows) + "\n")
PY
}
run() { python3 scripts/perf_gate_compare.py --baseline "$T/base.csv" --run "$@"; }
expect() {  # expect CODE NAME DIR
  local want=$1 name=$2 rc=0
  run "$3" > "$T/out.txt" 2>&1 || rc=$?
  if [ "$rc" -ne "$want" ]; then echo "FAIL $name: exit $rc, wanted $want"; cat "$T/out.txt"; exit 1; fi
  echo "ok   $name (exit $rc)"
}
gen "$T/ref" 1.0
python3 scripts/perf_gate_compare.py --make-baseline --baseline "$T/base.csv" --run "$T/ref" >/dev/null
[ "$(wc -l < "$T/base.csv")" -eq 19 ] || { echo "FAIL baseline should have 18 cells + header"; exit 1; }
gen "$T/same" 1.0;                 expect 0 "identical run passes" "$T/same"
gen "$T/faster" 0.9;               expect 0 "faster run passes" "$T/faster"
gen "$T/noise" 1.02;               expect 0 "+2% uniform passes" "$T/noise"
gen "$T/geo" 1.05;                 expect 1 "+5% uniform fails the geomean gate" "$T/geo"
gen "$T/cell" 1.0 1.15;            expect 1 "one cell +15% fails the cell gate (geomean ~ +0.8%)" "$T/cell"
gen "$T/cellok" 1.0 1.08;          expect 0 "one cell +8% passes" "$T/cellok"
gen "$T/miss" 1.0 1 "mB:128";      expect 1 "missing cell fails" "$T/miss"
gen "$T/bad" 1.0 1 "" "mE:512";    expect 1 "non-ok row fails" "$T/bad"
rc=0; python3 scripts/perf_gate_compare.py --baseline "$T/none.csv" --run "$T/same" >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 2 ] && echo "ok   no baseline -> exit 2" || { echo "FAIL no baseline: exit $rc"; exit 1; }
echo "perf_gate_test: all passed"
