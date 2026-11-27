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
#   EVENTS     perf event list (default: generic list below). EVENTS=zen: resolve a Zen event set on the compute node
#              from `perf list` by name, falling back to raw AMD codes (perf 4.18 on ARC lists no Zen 5 names); the
#              name -> code mapping is written to env.txt. All :u (perf_event_paranoid=2). More events than
#              counters = multiplexing (see the enabled_pct column).
#   RECORD=1   after the counter runs: perf record -g (cycles:u) of the K = Kc run of every (matrix, N, variant) ->
#              $OUTDIR/record_<matrix>_<N>_<variant>.txt (perf report, symbols only; perf.data deleted)
#   VERBOSE=1  one MKL_VERBOSE=1 run per (matrix, N) of each mkl* variant -> $OUTDIR/verbose_<matrix>_<N>_<v>.txt
#   RAPL=1     C12: try system-wide perf stat -e power/energy-pkg/ (result or error -> $OUTDIR/rapl.txt); if it works,
#              energy of each K = Kc run -> $OUTDIR/energy.csv (matrix,N,variant,iters,energy_j)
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
EVENTS="${EVENTS:-cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u,LLC-loads:u,LLC-load-misses:u,branch-misses:u}"
mkdir -p "$OUTDIR"
TMP="$(mktemp)"; PD="$TMP.pd"; trap 'rm -f "$TMP" "$PD" "$PD.old"' EXIT

EVENT_MAP=""
if [ "$EVENTS" = zen ]; then
  PL="$(perf list 2>&1 || true)"
  # pick LABEL RAWCODE NAME...: first NAME that `perf list` knows, else the raw code; prints the :u event
  pick() {
    local raw="$2" n; shift 2
    for n in "$@"; do
      if grep -qwF -- "$n" <<<"$PL"; then echo "$n:u"; return; fi
    done
    echo "r$raw:u"
  }
  E=()
  E+=("cycles:u" "instructions:u")
  E+=("$(pick fp_scalar 0408 fp_ops_retired_by_width.scalar_uops_retired)")
  E+=("$(pick fp_pack128 0808 fp_ops_retired_by_width.pack_128_uops_retired)")
  E+=("$(pick fp_pack256 1008 fp_ops_retired_by_width.pack_256_uops_retired)")
  E+=("$(pick fp_pack512 2008 fp_ops_retired_by_width.pack_512_uops_retired)")
  E+=("L1-dcache-loads:u" "L1-dcache-load-misses:u")
  E+=("$(pick l2_miss 0964 l2_cache_req_stat.ic_dc_miss_in_l2)")
  E+=("$(pick dtlb_miss_all ff45 ls_l1_d_tlb_miss.all)")
  E+=("$(pick dtlb_miss_l2 f045 ls_l1_d_tlb_miss.all_l2_miss)")
  E+=("$(pick fills_dram_io 4844 ls_any_fills_from_sys.dram_io_all)")
  E+=("$(pick fills_local_l2 0144 ls_any_fills_from_sys.local_l2)")
  E+=("$(pick fills_local_ccx 0244 ls_any_fills_from_sys.local_ccx)")
  E+=("branch-misses:u" "task-clock")
  EVENTS="$(IFS=,; echo "${E[*]}")"
  # label=event actually used (a name when perf list knows it, else r<code>:u)
  EVENT_MAP=""
  i=0
  for l in cycles instructions fp_scalar fp_pack128 fp_pack256 fp_pack512 L1-dcache-loads L1-dcache-load-misses l2_miss \
           dtlb_miss_all dtlb_miss_l2 fills_dram_io fills_local_l2 fills_local_ccx branch-misses task-clock; do
    EVENT_MAP+="$l=${E[$i]}"$'\n'; i=$((i + 1))
  done
fi

{
  echo "date: $(date -Is)"; echo "host: $(hostname)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "perf: $(perf --version 2>&1)"
  echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
  echo "events: $EVENTS"
  [ -z "$EVENT_MAP" ] || { echo "event_map (label=event used; raw = AMD PMC code, name absent from perf list):"; echo "$EVENT_MAP"; }
  echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES threads=$THREADS"
  lscpu
} > "$OUTDIR/env.txt"
RAPL_OK=0
if [ "${RAPL:-0}" = 1 ]; then
  perf stat -a -e power/energy-pkg/ sleep 1 > "$OUTDIR/rapl.txt" 2>&1
  if ! grep -qiE "not supported|not counted|error|permission|unknown|invalid" "$OUTDIR/rapl.txt" && grep -q "energy-pkg" "$OUTDIR/rapl.txt"; then
    RAPL_OK=1
    [ -f "$OUTDIR/energy.csv" ] || echo "matrix,N,variant,iters,energy_j" > "$OUTDIR/energy.csv"
  fi
  echo "RAPL usable: $RAPL_OK"
fi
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

# Optional extras: perf record, MKL_VERBOSE, energy. nnz and Kc as in the counter loop above.
if [ "${RECORD:-0}" = 1 ] || [ "${VERBOSE:-0}" = 1 ] || [ "$RAPL_OK" = 1 ]; then
  for name in $MATRICES; do
    path="$(grep -m1 "/$name\.csrbin\$" "$MANIFEST")"
    [ -n "$path" ] || continue
    for n in $PERF_NS; do
      for v in $VARIANTS; do
        line="$("$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" --perf-iters 0)" || continue
        nnz="${line##* }"
        kc="$(awk -v z="$nnz" -v n="$n" 'BEGIN { k = int(2e10 / (z * n) + 0.5); if (k < 20) k = 20; print k }')"
        if [ "${RECORD:-0}" = 1 ] && [ ! -s "$OUTDIR/record_${name}_${n}_${v}.txt" ]; then
          echo "record $name N=$n $v Kc=$kc"
          if perf record -g -e cycles:u -o "$PD" -- "$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" \
               --perf-iters "$kc" >/dev/null 2>"$TMP"; then
            perf report -i "$PD" --stdio --no-children --percent-limit 0.5 --sort dso,sym \
              > "$OUTDIR/record_${name}_${n}_${v}.txt" 2>&1
          else
            { echo "perf record failed"; cat "$TMP"; } > "$OUTDIR/record_${name}_${n}_${v}.txt"
          fi
          rm -f "$PD" "$PD.old"
        fi
        if [ "${VERBOSE:-0}" = 1 ] && [[ "$v" == mkl* ]] && [ ! -s "$OUTDIR/verbose_${name}_${n}_${v}.txt" ]; then
          MKL_VERBOSE=1 "$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" --perf-iters 3 \
            > "$OUTDIR/verbose_${name}_${n}_${v}.txt" 2>&1
        fi
        if [ "$RAPL_OK" = 1 ] && ! grep -q "^$name,$n,$v,$kc," "$OUTDIR/energy.csv"; then
          if perf stat -a -x, -e power/energy-pkg/ -o "$TMP" "$BIN" --matrix "$path" --variants "$v" --N "$n" \
               --threads "$THREADS" --perf-iters "$kc" >/dev/null; then
            awk -F, -v m="$name" -v n="$n" -v v="$v" -v k="$kc" \
              'NF >= 3 && $1 !~ /^#/ && $3 ~ /energy-pkg/ { print m "," n "," v "," k "," $1 }' "$TMP" >> "$OUTDIR/energy.csv"
          fi
        fi
      done
    done
  done
fi

# Validated timings of the same variants (ablations included) at all N.
TV="$(echo "$VARIANTS" | tr ' ' ',')"
for name in $MATRICES; do
  path="$(grep -m1 "/$name\.csrbin\$" "$MANIFEST")"
  [ -n "$path" ] || continue
  "$BIN" --matrix "$path" --exp "$EXP" --out "$OUTDIR/cpu_${name}.csv" --N "$NS" --threads "$THREADS" \
    --variants "$TV" --skip-existing
done
echo "done: $CSV and $OUTDIR/cpu_*.csv"
