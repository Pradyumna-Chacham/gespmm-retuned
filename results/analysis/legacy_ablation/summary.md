# Why our kernel beats the authors' at the same configuration (D-181)

Raw data: `results/raw/D181/ablation.csv` (8 matrices × N ∈ {16, 32, 64, 128, 512} × 12 variants, median of 30 runs,
RTX 5060 Ti, CUDA 12.9, `tools/legacy_ablation.cu`), `results/raw/D181/sass_counts.txt` (LDG / FFMA count per
kernel in the sm_120 SASS). Every variant's output is bit-identical to ours at the same CF (max |diff| = 0).

Geomean time ÷ our kernel at the same CF (`crc<CF, 8, 1, LDG = false>`):

| variant (one change at a time) | N = 16 | 32 | 64 | 128 | 512 |
|---|---|---|---|---|---|
| L1 authors' CF 1, verbatim | 1.800 | 1.781 | 1.673 | 1.530 | 1.294 |
| L1 + `const __restrict__` | 1.799 | 1.774 | 1.671 | 1.530 | 1.294 |
| L1 + loop bound `kk < min(32, hb - jj)` | **1.078** | **1.068** | **1.053** | **1.007** | **0.946** |
| L2 authors' CF 2, verbatim | 1.686 | 1.634 | 1.389 | 1.291 | 1.140 |
| L2 + `const __restrict__` | 1.685 | 1.634 | 1.389 | 1.315 | 1.141 |
| L2 + loop bound | 1.659 | 1.616 | 1.381 | 1.322 | 1.146 |
| L2 + loop bound + fast path for every full 64-column block | 1.654 | 1.615 | **0.959** | **0.963** | **0.973** |
| … + guarded loop tests `nout` once per tile, not per nonzero | **0.895** | **0.919** | 0.992 | 0.971 | 0.984 |

SASS (sm_120), whole kernel: verbatim `spmm_test1` has 8 LDG / 2 FFMA (inner loop not unrolled: one B load in
flight per warp); with the loop bound rewritten, 36 LDG / 30 FFMA (unrolled, like ours: 36 / 31). Verbatim
`spmm_test2`: 10 / 4; with the loop bound, 50 / 44, but the guarded last-block loop keeps one branch region per
nonzero (`if (nout > 0)`, `if (nout > 1)`), so its loads still issue one at a time.
