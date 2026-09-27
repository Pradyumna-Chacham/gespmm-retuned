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

## Credits

Based on [hgyhungry/ge-spmm](https://github.com/hgyhungry/ge-spmm) (MIT). Row-swizzle and vector-load ideas from Sputnik (Gale et al., SC'20).
