# GE-SpMM Retuned

A re-implementation and re-tuning of **GE-SpMM** (Huang et al., SC'20), a CSR sparse × dense matrix multiplication (SpMM) kernel for GNN workloads, on current NVIDIA GPUs (CUDA 12.9, up to Blackwell), with an OpenMP CPU counterpart and a learned per-matrix configuration selector.

CSC 548 (Parallel Systems) course project, NC State, Fall 2026. GPU track: Dilip Kumar. CPU track: Pradyumna Chacham.

## Results

All speedups are geometric means over (matrix, N) cells, N = 16 to 512, against the best cuSPARSE algorithm (GPU) or the best of MKL and AOCL-Sparse (CPU), with every compared variant timed in the same process.

| Result | Value |
|---|---|
| `auto` over best cuSPARSE, 118 matrices, RTX 5060 Ti (median of 3 replicas) | 1.36× |
| same, 27 held-out matrices the selector never saw | 1.18× |
| same, at N = 512 | 1.46× |
| GCN training epoch over the fastest of DGL, PyG and `torch.sparse` | 1.48× |
| `auto` retrained on an RTX PRO 6000 (5060 Ti-trained selector: 0.99×, a tie) | 1.15× |
| `auto` retrained on an RTX 2080 Super (5060 Ti-trained selector: 0.89×, a loss) | 1.07× |
| CPU merge-path kernel over the best of MKL and AOCL-Sparse, 16-core EPYC 9115 | 1.07× |
| same on a second AMD CPU (EPYC 8124P) | 1.04× |
| same against MKL on an Intel Xeon Silver 4110 (MKL is faster) | 0.83× |

Other findings:

- **The published kernel's loss on Blackwell is a compiler effect.** The authors' CF 2 kernel reaches only 0.91× cuSPARSE at N = 512 on the 5060 Ti. nvcc's `sm_120` code generation leaves it with one B load in flight per warp; on four older GPUs its time is 0.82 to 1.00 of our implementation's.
- **The selector must be trained per GPU.** The model transfers, its training data do not. Retrained selectors are in `results/campaign/final/sel_train_2080/` and `sel_train_pro6000/`; the header in `include/` is the 5060 Ti model. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).
- **Online autotuning beats the selector over long runs** (800 calls). Timing the selector's top four picks on the first calls (`config="hybrid"` in the PyTorch op) beats both.

Every design choice, with the baseline, the alternatives and the evidence, is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## What's here

- **GPU kernels** (`gpu/`): the authors' naive, CRC and CRC+CWM kernels ported to CUDA 12.9 (`legacy_kernels.cuh`); our templated row-split kernel over coarsening factor, rows per block, vector width, read-only loads and row swizzle (`gespmm.cuh`); a deterministic merge-path kernel for skewed graphs (`merge_spmm.cuh`); fp16 and bf16 paths; cuSPARSE, dgSPARSE and Sputnik baselines; the benchmark driver `bench_gpu`.
- **CPU kernels** (`cpu/`): OpenMP row-split SpMM with static, dynamic and guided schedules, cache blocking, scalar, AVX2 and AVX-512 paths, and merge path; MKL and AOCL-Sparse baselines; the driver `bench_cpu`.
- **Selector** (`include/selector_generated.hpp`, `include/rulebook_generated.hpp`): a kNN over a small portfolio of row-split and merge-path configurations, chosen from five cheap matrix features, compiled to a C++ header; a deterministic rulebook as the explainable comparison.
- **PyTorch operator** (`torch_ext/`): a differentiable `spmm` with fp32, fp16 and bf16 features, sum and max aggregation, and `config="auto"` or `"hybrid"`. See [`torch_ext/README.md`](torch_ext/README.md).
- **Tools** (`tools/`): matrix conversion and feature extraction, the synthetic density × skew generator, bandwidth, STREAM and FMA-peak microbenchmarks.
- **Scripts** (`scripts/`): Slurm jobs, campaign orchestration, data preparation and the analysis that produces every figure and table.
- **Tests** (`tests/`): CSR, generator, reference, kernel, merge-path, selector and rulebook tests, run with `ctest`.
- **Container** (`container/`): a Singularity definition with the full toolchain. See [`container/README.md`](container/README.md).

## Build

```bash
cmake -S . -B build            # GPU targets auto-enable when nvcc is found
cmake --build build -j
ctest --test-dir build
```

CPU only: `-DGESPMM_ENABLE_CUDA=OFF`. Default CUDA architectures: `61;75;86;89;120` (Pascal to Blackwell). The MKL and AOCL-Sparse baselines build only when CMake finds them.

On NC State ARC, `source scripts/env_arc.sh` first (loads `nvhpc/25.5`, CUDA 12.9). Build and benchmark inside Slurm jobs, not on the login node.

PyTorch operator: `pip install --no-build-isolation .` from the repository root (needs nvcc 12.x and PyTorch with CUDA).

## Running the benchmark campaigns (Slurm)

```bash
bash scripts/sync_arc.sh                  # from a workstation: code + .git to ARC (never touches results)
bash scripts/run_all.sh phase1 --mini     # on ARC: short dress rehearsal on 5 small matrices
bash scripts/run_all.sh phase1            # first campaign: paper reproduction, autotune, timing modes, CPU, cross-GPU
bash scripts/run_all.sh phase2            # selector: held-out evaluation, then deployed model + GCN
bash scripts/run_nov2026.sh phase1        # second campaign (merge path, row binning, selector retraining); then phase2, phase3
bash scripts/status.sh                    # progress, failures, flagged (noisy / throttled) rows
bash scripts/resubmit_failed.sh           # re-queue only what is missing (idempotent)
bash scripts/analyze.sh                   # figures and tables -> results/analysis/SUMMARY.md
```

Settings live in `scripts/campaign.env`. The selector evaluation and the model card are regenerated with `python scripts/analysis/sel_eval.py` (no GPU needed).

## Credits

Based on [hgyhungry/ge-spmm](https://github.com/hgyhungry/ge-spmm) (MIT). Row-swizzle and vector-load ideas from Sputnik (Gale et al., SC'20); merge-path SpMM after Merrill and Garland (SC'16).
