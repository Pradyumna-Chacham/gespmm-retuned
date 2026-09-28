# GE-SpMM Retuned

Re-implementing and re-tuning **GE-SpMM** (Huang et al., SC'20), a CSR sparse × dense matrix multiplication (SpMM) kernel for GNN workloads, on current NVIDIA GPUs (CUDA 12.9, Blackwell), with an OpenMP CPU control and a controlled density × skew study.

> Work in progress. CSC 548 (Parallel Systems) course project, NC State, Fall 2026.

## What's here (planned)

- **Paper reproduction:** the original naive / CRC / CRC+CWM kernels, ported to CUDA 12.9 and compared against the modern `cusparseSpMM` API.
- **Retuned kernel:** one templated kernel over coarsening factor, rows per block, vector width, read-only cache hints, and skew-aware row ordering, with per-matrix autotuning.
- **Learned kernel selector:** a small decision tree that predicts the best config from matrix features, compiled to a C++ header and evaluated on held-out graphs.
- **Sparsity study:** a synthetic generator with independent density and degree-skew knobs, used to test when coalesced row caching and warp merging pay off.
- **CPU control:** OpenMP row-parallel SpMM with cache blocking, scheduling sweep, SIMD, and an MKL baseline on the same node.
- **PyTorch op:** the kernel as a custom op, benchmarked in a GCN.

## Build

```bash
cmake -S . -B build            # GPU targets auto-enable when nvcc is found
cmake --build build -j
ctest --test-dir build
```

CPU-only: `-DGESPMM_ENABLE_CUDA=OFF`. Default CUDA archs: `61;75;86;89;120`.

On NCSU ARC: `source scripts/env_arc.sh` first (loads `nvhpc/25.5` = CUDA 12.9).

## Running the benchmark campaign (Slurm)

```bash
bash scripts/sync_arc.sh                  # from the Mac: code + .git to ARC (never touches results)
bash scripts/run_all.sh phase1 --mini     # on ARC: 30-minute dress rehearsal on 5 small matrices
bash scripts/run_all.sh phase1            # the full campaign: X1 X2 X4 X6 X7 X8 X12 with dependencies
bash scripts/status.sh                    # progress, failures, flagged (noisy / throttled) rows
bash scripts/resubmit_failed.sh           # re-queue only what is missing (idempotent)
bash scripts/run_all.sh phase2            # selector: held-out X10, then deployed model + GCN (X11)
bash scripts/analyze.sh                   # every figure and table -> results/analysis/SUMMARY.md
```

Settings live in `scripts/campaign.env`; every design choice is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Credits

Based on [hgyhungry/ge-spmm](https://github.com/hgyhungry/ge-spmm) (MIT). Row-swizzle and vector-load ideas from Sputnik (Gale et al., SC'20).
