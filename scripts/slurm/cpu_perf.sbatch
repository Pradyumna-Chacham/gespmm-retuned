#!/usr/bin/env bash
#SBATCH -J gespmm-cpuperf
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o logs/cpu_perf_%j.out
# B1 CPU profiling (docs/PHASE3_IMPLEMENTATION.md 5.1): hardware counters via `perf stat` for each
# (matrix, N, variant) at K = 0 and K = Kc multiplies (bench_cpu --perf-iters), then validated timing runs
# of the same variants at all six N. Same node type as cpu_array.sbatch (host CPU of the GPU results, D-071).
#   mkdir -p logs && sbatch scripts/slurm/cpu_perf.sbatch
# Environment overrides (submit with --export=ALL after exporting them; never --export=ALL,X=a,b):
#   MATRICES   names (default: email-EuAll roadNet-CA cora web-Google)
#   VARIANTS   space-separated (default: omp:dynamic:64 omp:static:0 merge mkl omp:dynamic:64+pf8 merge:4 merge:16)
#   PERF_NS    counter-run N values (default: 16 512)
#   NS         timing-run N list (default: 16,32,64,128,256,512)
#   OUTDIR     output directory (default results/raw/B1)   EXP  experiment id in the timing CSVs (default B1)
#   SKIP_BUILD=1  use the existing binary (cpu_b2b.sbatch builds once)
#   THREADS    (default 16)   MANIFEST (default ~/gespmm-data/manifest.txt)   BUILD (default build-arc)
# Re-submitting is safe: counter rows already in perf.csv are skipped, finished timing CSVs are skipped.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
export OMP_PROC_BIND=close OMP_PLACES=cores
# Build on the compute node (never on the login node), so the binary matches this checkout's commit.
[ "${SKIP_BUILD:-0}" = 1 ] || BUILD_DIR="${BUILD:-build-arc}" bash scripts/arc/build.sh || { echo "build failed"; exit 1; }

MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifest.txt}"
MATRICES="${MATRICES:-email-EuAll roadNet-CA cora web-Google}"
VARIANTS="${VARIANTS:-omp:dynamic:64 omp:static:0 merge mkl omp:dynamic:64+pf8 merge:4 merge:16}"
PERF_NS="${PERF_NS:-16 512}"
NS="${NS:-16,32,64,128,256,512}"
THREADS="${THREADS:-16}"
BIN="./${BUILD:-build-arc}/bench_cpu"
OUTDIR="${OUTDIR:-results/raw/B1}"
EXP="${EXP:-B1}"
CSV="$OUTDIR/perf.csv"
EVENTS="cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u,LLC-loads:u,LLC-load-misses:u,branch-misses:u"
mkdir -p "$OUTDIR"
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT

{
  echo "date: $(date -Is)"; echo "host: $(hostname)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "perf: $(perf --version 2>&1)"
  echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
  echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES threads=$THREADS"
  lscpu
} > "$OUTDIR/env.txt"
[ -f "$CSV" ] || echo "matrix,N,variant,iters,nnz,event,count,enabled_pct" > "$CSV"

# One perf stat run; appends its rows to perf.csv. Args: matrix-path name N variant K nnz.
perf_run() {
  local path="$1" name="$2" n="$3" v="$4" k="$5" nnz="$6"
  perf stat -x, -e "$EVENTS" -o "$TMP" "$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" \
    --perf-iters "$k" >/dev/null || { echo "perf run failed: $name N=$n $v K=$k"; return 1; }
  # perf -x, line: value,unit,event,run-time,enabled-pct[,...]; "<not supported>" / "<not counted>" -> empty count
  awk -F, -v m="$name" -v n="$n" -v v="$v" -v k="$k" -v z="$nnz" \
    'NF >= 5 && $1 !~ /^#/ { c = $1; if (c !~ /^[0-9]+$/) c = ""; print m "," n "," v "," k "," z "," $3 "," c "," $5 }' "$TMP" >> "$CSV"
}

for name in $MATRICES; do
  path="$(grep -m1 "/$name\.csrbin\$" "$MANIFEST")"
  [ -n "$path" ] || { echo "matrix $name not in $MANIFEST"; continue; }
  for n in $PERF_NS; do
    for v in $VARIANTS; do
      if grep -q "^$name,$n,$v,0," "$CSV" && grep -q "^$name,$n,$v,[1-9][0-9]*," "$CSV"; then continue; fi
      # K = 0 first: the run that prints nnz (stdout `perf_iters K variant N nnz`).
      line="$("$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" --perf-iters 0)" \
        || { echo "skip $name N=$n $v (bench_cpu failed, e.g. no MKL)"; continue; }
      nnz="${line##* }"
      kc="$(awk -v z="$nnz" -v n="$n" 'BEGIN { k = int(2e10 / (z * n) + 0.5); if (k < 20) k = 20; print k }')"
      echo "perf $name N=$n $v nnz=$nnz Kc=$kc"
      perf_run "$path" "$name" "$n" "$v" 0 "$nnz"
      perf_run "$path" "$name" "$n" "$v" "$kc" "$nnz"
    done
  done
done

# Validated timings of the same variants (ablations included) at all N.
TV="$(echo "$VARIANTS" | tr ' ' ',')"
for name in $MATRICES; do
  path="$(grep -m1 "/$name\.csrbin\$" "$MANIFEST")"
  [ -n "$path" ] || continue
  "$BIN" --matrix "$path" --exp "$EXP" --out "$OUTDIR/cpu_${name}.csv" --N "$NS" --threads "$THREADS" \
    --variants "$TV" --skip-existing
done
echo "done: $CSV and $OUTDIR/cpu_*.csv"
