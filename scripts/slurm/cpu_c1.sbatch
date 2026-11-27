#!/usr/bin/env bash
#SBATCH -J gespmm-C1
#SBATCH -p turin
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:30:00
#SBATCH -o logs/cpu_c1_%j.out
# C1 (docs/review/CPU.md): which instruction set MKL uses on the EPYC 9115, and whether forcing AVX-512 changes it.
# For each MKL_ENABLE_INSTRUCTIONS setting (unset, AVX512, AVX2), on 4 matrices at N = 16 and 512:
#   (a) MKL_VERBOSE=1 output of a short mkl run  -> results/raw/C1/verbose_<isa>_<matrix>_<N>.txt
#   (b) perf stat with the Zen FP-width counters (fp_ops_retired_by_width.*: scalar / 128 / 256 / 512-bit uops)
#       for mkl and for our row and merge kernels, at K = 0 and K = Kc multiplies -> results/raw/C1/perf.csv
# The timing comparison is a separate cpu_array.sbatch run per setting (scripts/sprint/cpu_p0.sh c1).
# Submit through scripts/sprint/cpu_p0.sh (it restricts the job to the EPYC 9115 nodes c0-c3, c54-c56).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
BIN="./${BUILD:-build-cpu}/bench_cpu"
OUT="${OUT:-results/raw/C1}"
MANIFEST="${MANIFEST:-$HOME/gespmm-data/manifests/nov2026/all.txt}"
MATRICES="${MATRICES:-email-EuAll roadNet-CA cora web-Google}"
THREADS="${THREADS:-16}"
mkdir -p "$OUT"
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT

# Zen 4/5 FP-width events, as this node's perf names them (empty if perf does not list them)
FPEV="$(perf list 2>/dev/null | grep -oE 'fp_ops_retired_by_width\.[a-z0-9_]+' | sort -u | paste -sd, -)"
# perf 4.18 (RHEL 8) has no Zen 5 event names: raw PMCx008 (FpOpsRetiredByWidth), umask 0x04 scalar, 0x08 128-bit,
# 0x10 256-bit, 0x20 512-bit. The omp:dynamic:64@256 control (AVX2 build of our kernel) checks the umask mapping.
[ -n "$FPEV" ] || FPEV="r0408:u,r0808:u,r1008:u,r2008:u"
EVENTS="cycles:u,instructions:u,task-clock${FPEV:+,$FPEV}"
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "commit: $(git rev-parse --short HEAD 2>/dev/null)"
  echo "perf: $(perf --version 2>&1)"; echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
  echo "fp-width events: ${FPEV:-none listed}"
  echo "OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES threads=$THREADS"
  lscpu
} > "$OUT/env.txt"
[ -f "$OUT/perf.csv" ] || echo "isa,matrix,N,variant,iters,nnz,event,count,enabled_pct" > "$OUT/perf.csv"

for isa in default AVX512 AVX2; do
  if [ "$isa" = default ]; then unset MKL_ENABLE_INSTRUCTIONS; else export MKL_ENABLE_INSTRUCTIONS="$isa"; fi
  for name in $MATRICES; do
    path="$(grep -m1 "/$name\.csrbin\$" "$MANIFEST")"
    [ -n "$path" ] || { echo "matrix $name not in $MANIFEST"; continue; }
    for n in 16 512; do
      MKL_VERBOSE=1 "$BIN" --matrix "$path" --variants mkl --N "$n" --threads "$THREADS" --perf-iters 3 \
        > "$OUT/verbose_${isa}_${name}_${n}.txt" 2>&1 || echo "verbose run failed: $isa $name N=$n"
      vs="mkl"; [ "$isa" = default ] && vs="mkl omp:dynamic:64 merge omp:dynamic:64@256"   # our kernels do not depend on the MKL setting
      for v in $vs; do
        line="$("$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" --perf-iters 0)" \
          || { echo "skip $isa $name N=$n $v"; continue; }
        nnz="${line##* }"
        kc="$(awk -v z="$nnz" -v n="$n" 'BEGIN { k = int(2e10 / (z * n) + 0.5); if (k < 20) k = 20; print k }')"
        for k in 0 "$kc"; do
          perf stat -x, -e "$EVENTS" -o "$TMP" "$BIN" --matrix "$path" --variants "$v" --N "$n" --threads "$THREADS" \
            --perf-iters "$k" >/dev/null || { echo "perf run failed: $isa $name N=$n $v K=$k"; continue; }
          awk -F, -v i="$isa" -v m="$name" -v n="$n" -v v="$v" -v k="$k" -v z="$nnz" \
            'NF >= 5 && $1 !~ /^#/ { c = $1; if (c !~ /^[0-9.]+$/) c = ""; print i "," m "," n "," v "," k "," z "," $3 "," c "," $5 }' \
            "$TMP" >> "$OUT/perf.csv"
        done
        echo "done $isa $name N=$n $v Kc=$kc"
      done
    done
  done
done
grep -h "MKL_VERBOSE" "$OUT"/verbose_*_cora_16.txt 2>/dev/null | head -12
echo "done: $OUT"
