# Analysis summary

Generated 2026-09-27 21:19 by `scripts/analysis/analyze.py`.

## Data coverage

| experiment | backend | rows | valid | matrices | not ok |
|---|---|---|---|---|---|
| pilot_X1 | gpu | 1344 | 1344 | 16 | 0 |
| pilot_X10 | gpu | 36 | 36 | 6 | 0 |
| pilot_X2 | gpu | 3487 | 3487 | 16 | 0 |
| pilot_X7 | cpu | 704 | 704 | 16 | 0 |
| pilot_X8 | cpu | 64 | 64 | 4 | 0 |

Profiled (Nsight Compute): 2 matrices, 56 variant calls.

Wrong results: **0**

## Provenance

- **commits:** `940f296a63b4` (5599), `9ca62e726cd4-dirty` (36)
- **run ids:** `pilot-20260927` (5635)
- **devices:** `NVIDIA GeForce RTX 5060 Ti` (4867), `AMD EPYC 9115 16-Core Processor` (768)
- **hosts:** `c10` (1134), `c5` (912), `c4` (782), `c6` (650), `c27` (636), `c8` (557), `c9` (526), `c7` (438)
- ⚠ 36 rows come from uncommitted code (`-dirty`); final runs must use a clean, tagged build.

## Reproduction

- **T1 · Geometric-mean speedups by N (Table VII analogue).** At N = 512: tuned vs best cuSPARSE 1.53× [1.31, 1.81]; the authors' CF 2 kernel vs best cuSPARSE 1.02× [0.84, 1.22] (paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L 15/0/1. [T1_speedups.csv](tables/T1_speedups.csv)

| N | matrices | tuned / cuSPARSE-best | authors CF2 / cuSPARSE-best | tuned / authors CF2 | ours / authors, same cfg | W/T/L vs cuSPARSE | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 16 | 16 | 0.98× [0.82, 1.14] | 0.37× [0.26, 0.51] | 2.62× [2.00, 3.41] | 1.94× [1.66, 2.25] | 9/0/7 | 0.94 |
| 32 | 16 | 1.07× [0.92, 1.22] | 0.45× [0.32, 0.60] | 2.39× [1.83, 3.11] | 1.80× [1.54, 2.09] | 9/2/5 | 0.211 |
| 64 | 16 | 1.28× [1.09, 1.48] | 0.62× [0.44, 0.82] | 2.07× [1.56, 2.73] | 1.47× [1.20, 1.78] | 13/0/3 | 0.00919 |
| 128 | 16 | 1.38× [1.18, 1.63] | 0.74× [0.57, 0.96] | 1.85× [1.47, 2.31] | 1.37× [1.15, 1.62] | 14/0/2 | 0.00168 |
| 256 | 16 | 1.47× [1.25, 1.76] | 0.89× [0.70, 1.12] | 1.66× [1.39, 1.98] | 1.26× [1.10, 1.45] | 15/0/1 | 0.000305 |
| 512 | 16 | 1.53× [1.31, 1.81] | 1.02× [0.84, 1.22] | 1.51× [1.30, 1.74] | 1.18× [1.06, 1.33] | 15/0/1 | 0.000214 |

- **F1 · GFLOPS per matrix: authors' CF 2 vs ours tuned vs best cuSPARSE.** At N = 512, the tuned kernel beats the best cuSPARSE algorithm on 15 of 16 matrices (sorted by mean degree, top = sparsest). [F1_gflops_per_matrix.png](figures/F1_gflops_per_matrix.png)
- **F3 · Which coarsening factor wins (the paper fixed CF = 2; its Fig. 9).** Best CF across all (matrix, N): CF 1 ×81, CF 2 ×13, CF 4 ×1, CF 8 ×1. [F3_best_cf_counts.png](figures/F3_best_cf_counts.png)
- **F4 · Same algorithm, same settings: authors' code vs our implementation.** Geomean of ours ÷ authors at identical settings (all N): Alg. 1 1.16×, CF 1 1.72×, CF 2 1.48×, CF 4 1.54×, CF 8 1.29×. Differences are implementation, not algorithm. [F4_authors_vs_ours_same_config.png](figures/F4_authors_vs_ours_same_config.png)
- **T2 · Nsight Compute counters (Tables V/VI analogue).** paper_er_m16_d10, N = 512: CRC cuts global-load sectors 1.34× and moves load efficiency 69% → 92% (paper, Pascal: 2.4×, 69% → 92%). [T2_ncu_counters.csv](tables/T2_ncu_counters.csv)
## Hypotheses

- **F5 · H1: does CRC pay off only for long rows?** Spearman rank correlation of CRC's speedup with tile fill: N=32: ρ=0.53 (p=0.035, n=16); N=128: ρ=0.59 (p=0.016, n=16); N=512: ρ=0.67 (p=0.0045, n=16). H1 predicts ρ > 0.8. [F5_H1_crc_vs_degree.png](figures/F5_H1_crc_vs_degree.png)
- **F6 · H2: best coarsening factor over the density × skew grid.** 5 of 30 grid cells measured. At N = 512 the best CF is 1 in 5 cells. H2 predicts the best CF falls as skew rises. [F6_H2_best_cf_heatmap.png](figures/F6_H2_best_cf_heatmap.png)
- **F7 · H3: is the skew penalty specific to the GPU?** At N = 512, the GPU's advantage over cuSPARSE vs skew: Spearman ρ = -0.24 (n = 16). Lowest: wiki-Talk (CoV 47.6) at 0.84×; swizzle is the best choice on 3 of 16 matrices. [F7_H3_skew.png](figures/F7_H3_skew.png)
- **F8 · H4: does the CPU close the gap at small N?** Geomean GPU speedup over the best CPU variant: N=16: 1.2×, N=128: 4.8×, N=512: 5.4×. Spearman ρ(N, speedup) = 0.66; H4 predicts the ratio grows with N. [F8_H4_gpu_vs_cpu_by_N.png](figures/F8_H4_gpu_vs_cpu_by_N.png)
## Tuning and ablations

- **F11 · How much does per-matrix tuning buy over the paper's fixed settings?** Tuning gains 1.34× [1.28, 1.41] over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max 2.69×. [F11_tuning_gain_ecdf.png](figures/F11_tuning_gain_ecdf.png)
- **F13 · Learned configuration selector: how close to the best configuration?** Held-out (6 matrices, 36 samples), geomean t_best ÷ t_chosen: selector 0.796, paper default 0.884, best fixed 0.761, perfect choice within the 3-config portfolio 0.912. Leave-one-matrix-out: 0.902. Depth 4 chosen by CV on training matrices. Measured in the kernel launcher (X10, 36 runs): 0.800 of the X2 oracle (held-out: the deployed tree never saw these matrices). [F13_selector.png](figures/F13_selector.png)
- **F12 · Ablations at N = 512: vector width, read-only path, row swizzle.** Geomean at N = 512: vector loads 1.020×, read-only path 1.001×, row swizzle 0.944× (swizzle only re-runs each matrix's 3 fastest configs). [F12_ablations.png](figures/F12_ablations.png)
## Scaling

- **F9 · CPU strong scaling (course-required scaling plot).** N = 128, omp dynamic 64. Speedup at 16 threads (Amdahl serial fraction s): grid_d128_cov4 12.5× (s=0.018); grid_d16_cov1 12.1× (s=0.021); paper_er_m16_d10 13.1× (s=0.014); web-Google 11.0× (s=0.031). [F9_cpu_strong_scaling.png](figures/F9_cpu_strong_scaling.png)
- **F10 · Problem-size scaling (d = 16, CoV = 1).** At N = 512, tuned GFLOPS from M = 262144 to 1048576: 496 → 218. [F10_size_scaling.png](figures/F10_size_scaling.png)
## CPU variants

- **T3 · CPU variants at N = 512, 16 threads.** 16-thread speedup over serial: geomean 9.0×. MKL vs best OpenMP: 1.42×. Blocking vs row-parallel: 0.72×. AVX2 and scalar vs AVX-512: 1.01× / 0.90×. [T3_cpu_variants.csv](tables/T3_cpu_variants.csv)
## End to end (PyTorch)

- **T5 · End to end: 2-layer GCN training epoch and aggregation time (PyTorch op).** Training epoch vs torch.sparse (cuSPARSE, incl. its backward): geomean 2.30× faster (max 6.98× on grid_d16_cov1, hidden 16); aggregation alone 1.76×; selector vs paper config on aggregation 1.17× (max 2.12×). Features and labels are random with the real datasets' dimensions. [T5_gcn.csv](tables/T5_gcn.csv)
## Profiling

- **F14 · Roofline: where each kernel sits (Nsight Compute, base clocks).** 56 profiled calls; median arithmetic intensity 0.82 flop per DRAM byte (0.5 if every B read hit DRAM). Median DRAM bandwidth 323 GB/s, max 391 of 448. [F14_roofline.png](figures/F14_roofline.png)
- **F15 · Why warps wait: stall reasons per variant.** Dominant stall on paper_er_m16_d10 at N = 512: long scoreboard (memory-latency bound, as expected for SpMM). [F15_stalls.png](figures/F15_stalls.png)
## Measurement quality

- **F17 · Measurement noise: trial-to-trial coefficient of variation.** 44 of 5635 measurements have CV > 5% (flagged for re-runs); GPU median CV 0.06%. [F17_noise.png](figures/F17_noise.png)
