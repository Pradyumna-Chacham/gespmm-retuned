#!/usr/bin/env bash
#SBATCH -J gespmm-stream
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -o logs/stream_%j.out
# CPU roofline ceilings on the EPYC 9115 host of the 5060 Ti nodes (same node type as cpu_array.sbatch, D-071):
# STREAM-style bandwidth (tools/stream_bench.c) at 1-16 threads with close and spread binding, plus FMA peak.
#   mkdir -p logs && sbatch scripts/slurm/stream.sbatch     (OUT=results/raw/<dir> sbatch --export=ALL ... for other nodes)
# Output: results/raw/STREAM/stream.csv (bind,threads,kernel,n,best,avg; GB/s or GFLOP/s) and env.txt.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh >/dev/null 2>&1
OUT="${OUT:-results/raw/STREAM}"  # set OUT for node checks, so D-183 (c4) is kept
mkdir -p "$OUT" build-arc
gcc -O3 -march=znver4 -fopenmp tools/stream_bench.c -o "build-arc/stream_bench_$(hostname -s)" || { echo "build failed"; exit 1; }
{ echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "commit: $(git rev-parse --short HEAD 2>/dev/null)";
  gcc --version | head -1; lscpu; numactl -H 2>/dev/null; grep -E "MemTotal" /proc/meminfo
  dmidecode -t memory 2>/dev/null | grep -E "Speed|Size" | sort | uniq -c; } > "$OUT/env.txt"
echo "bind,threads,kernel,n,best,avg" > "$OUT/stream.csv"
for bind in close spread; do
  for t in 1 2 4 8 12 16; do
    OMP_PROC_BIND=$bind OMP_PLACES=cores OMP_NUM_THREADS=$t "./build-arc/stream_bench_$(hostname -s)" $((1 << 27)) 20 \
      | sed "s/^/$bind,/" >> "$OUT/stream.csv" || echo "run failed: $bind $t"
  done
done
cat "$OUT/stream.csv"
