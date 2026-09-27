#!/usr/bin/env bash
#SBATCH -J gespmm-e1
#SBATCH -p rtx5060ti16g
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o e1_check_%j.out
# E1 toolchain check on a primary GPU node. Submit from the repo root:
#   sbatch scripts/arc/e1_check.sbatch          (or: bash scripts/arc/e1_check.sbatch inside srun)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/env_arc.sh

echo "== node: $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
lscpu | grep -E "Model name|^CPU\(s\)"
nvcc --version | tail -2

echo "== build"
cmake -S . -B build-arc -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build-arc -j 16 || exit 1
echo "embedded archs: $(cuobjdump --list-elf build-arc/hello_gpu | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' ')"   # expect sm_61..sm_120

echo "== run"
./build-arc/hello_gpu || exit 1
(cd build-arc && ctest --output-on-failure) || exit 1

echo "== ncu counter permission"
ncu --metrics sm__cycles_elapsed.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum \
    --kernel-name saxpy ./build-arc/hello_gpu 2>&1 | tail -8
if ncu --metrics sm__cycles_elapsed.sum ./build-arc/hello_gpu 2>&1 | grep -q ERR_NVGPUCTRPERM; then
  echo "NCU_COUNTERS=BLOCKED"
else
  echo "NCU_COUNTERS=OK"
fi

echo "== cpu counters (for Dilip)"
echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
# paranoid=2 allows user-mode (:u) counters on your own processes; likwid-accessD is broken on ARC, use perf.
perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses -- ./build-arc/test_smoke 2>&1 | tail -9

echo "== outbound internet"
curl -sS -o /dev/null -w "sparse.tamu.edu HTTP %{http_code}\n" --max-time 10 https://sparse.tamu.edu/ || echo "NO_INTERNET"
