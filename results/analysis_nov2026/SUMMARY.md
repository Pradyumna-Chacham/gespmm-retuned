# Analysis summary

Generated 2026-11-11 21:16 by `scripts/analysis/analyze.py`.

## Data coverage

| experiment | backend | rows | timed and valid | matrices | not ok (status) |
|---|---|---|---|---|---|
| Y10 | gpu | 486 | 480 | 27 | 6 |
| Y16 | gpu | 96 | 0 | 6 | 0 |
| Y2 | gpu | 63050 | 62552 | 118 | 498 |
| Y7 | cpu | 12508 | 12508 | 118 | 0 |
| Y8 | cpu | 2592 | 2592 | 12 | 0 |

Profiled (Nsight Compute): 18 matrices, 1095 variant calls.

Wrong results: **0**

## Provenance

- **commits:** `adca363c9265` (63146), `815b54ff5e62` (15100), `6e867aa6775c` (486)
- **run ids:** `nov2026` (78732)
- **devices:** `NVIDIA GeForce RTX 5060 Ti` (63632), `AMD EPYC 9115 16-Core Processor` (15100)
- **hosts:** `c52` (11191), `c4` (11158), `c7` (10454), `c10` (9965), `c9` (9560), `c53` (9513), `c58` (8532), `c51` (8359)

## Reproduction

- **T1 · Geometric-mean speedups by N (Table VII analogue).** At N = 512: tuned vs best cuSPARSE 1.58× [1.50, 1.68] over 115 matrices with both timings (116 listed); the authors' CF 2 kernel vs best cuSPARSE – (paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L 110/2/3. Tuned includes merge path and binning; row split alone: 1.53× [1.43, 1.63]. [T1_speedups.csv](tables/T1_speedups.csv)

| N | matrices | pairs | tuned / cuSPARSE-best | authors CF2 / cuSPARSE-best | tuned / authors CF2 | ours / authors, same cfg | tuned (row split only) / cuSPARSE-best | W/T/L vs cuSPARSE | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 118 | 118 | 1.51× [1.42, 1.60] | – | – | – | 1.13× [1.04, 1.23] | 100/0/18 | 2.6e-17 |
| 32 | 118 | 118 | 1.28× [1.23, 1.32] | – | – | – | 1.11× [1.04, 1.17] | 103/2/13 | 1.56e-17 |
| 64 | 118 | 118 | 1.37× [1.31, 1.43] | – | – | – | 1.25× [1.17, 1.33] | 107/2/9 | 1.05e-19 |
| 128 | 118 | 118 | 1.52× [1.44, 1.61] | – | – | – | 1.39× [1.29, 1.49] | 115/1/2 | 5.3e-21 |
| 256 | 118 | 118 | 1.57× [1.49, 1.67] | – | – | – | 1.48× [1.37, 1.58] | 115/0/3 | 6.33e-21 |
| 512 | 116 | 115 | 1.58× [1.50, 1.68] | – | – | – | 1.53× [1.43, 1.63] | 110/2/3 | 3.93e-20 |

- **F1 · GFLOPS per matrix: authors' CF 2 vs ours tuned vs best cuSPARSE.** At N = 512, the tuned kernel beats the best cuSPARSE algorithm on 112 of 115 matrices with both timings (strict, ratio > 1); with T1's noise band: 110/2/3 (W/T/L). Bars sorted by mean degree, top = sparsest. [F1_gflops_per_matrix.png](figures/F1_gflops_per_matrix.png)
- **F3 · Which coarsening factor wins (the paper fixed CF = 2; its Fig. 9).** Best CF across all (matrix, N): CF 1 ×378, CF 2 ×317, CF 4 ×7, CF 8 ×3. [F3_best_cf_counts.png](figures/F3_best_cf_counts.png)
- **F4 · Same algorithm, same settings: authors' code vs our implementation** — _skipped: no paired legacy/ours rows_
- **T2 · Nsight Compute counters (Tables V/VI analogue).** 18 matrices profiled. [T2_ncu_counters.csv](tables/T2_ncu_counters.csv)
## Hypotheses

- **F5 · H1: does CRC pay off only for long rows?** Spearman rank correlation of CRC's speedup with tile fill: N=32: ρ=0.35 (p=8e-05, n=118); N=128: ρ=0.47 (p=8.9e-08, n=118); N=512: ρ=0.56 (p=9.5e-11, n=115). H1 predicts ρ > 0.8. H1 not supported: ρ < 0.8 at every N. [F5_H1_crc_vs_degree.png](figures/F5_H1_crc_vs_degree.png)
- **F6 · H2: best coarsening factor over the density × skew grid.** 42 of 42 grid cells measured. Cells by best CF, and Spearman ρ(CoV, best CF) pooled over cells: N = 16: CF 1: 19, CF 2: 23; ρ = 0.22 (p = 0.17); N = 32: CF 1: 31, CF 2: 11; ρ = -0.19 (p = 0.23); N = 64: CF 1: 42; ρ undefined (constant); N = 128: CF 1: 42; ρ undefined (constant); N = 256: CF 1: 42; ρ undefined (constant); N = 512: CF 1: 42; ρ undefined (constant). H2 predicts ρ < 0. H2 not supported (best CF is 1 in all cells at N = 64, 128, 256, 512; mixed at N = 16, 32). [F6_H2_best_cf_heatmap.png](figures/F6_H2_best_cf_heatmap.png)
- **F7 · H3: is the skew penalty specific to the GPU?** At N = 512, the GPU's advantage over cuSPARSE vs skew: Spearman ρ = -0.30 (n = 115). Lowest: email-Eu-core-temporal (CoV 1.3) at 0.81×; swizzle is the best choice on 32 of 115 matrices. [F7_H3_skew.png](figures/F7_H3_skew.png)
- **F8 · H4: does the CPU close the gap at small N?** Geomean GPU speedup over the best CPU variant: N=16: 1.9×, N=32: 2.7×, N=64: 3.2×, N=128: 4.1×, N=256: 4.5×, N=512: 4.8×. Spearman ρ(N, speedup) = 0.58; H4 predicts the ratio grows with N. [F8_H4_gpu_vs_cpu_by_N.png](figures/F8_H4_gpu_vs_cpu_by_N.png)
- **F30 · H6 / H8: merge path and row binning vs the best row split, by skew.** Geomean of best row split ÷ best merge path, per N: N = 16: 1.721× over 59 matrices with CoV ≥ 2 (54 wins), 0.775× over 22 with CoV < 1 (0 wins); N = 32: 1.263× over 59 matrices with CoV ≥ 2 (40 wins), 0.804× over 22 with CoV < 1 (0 wins); N = 64: 1.011× over 59 matrices with CoV ≥ 2 (29 wins), 0.729× over 22 with CoV < 1 (1 wins); N = 128: 1.064× over 59 matrices with CoV ≥ 2 (29 wins), 0.786× over 22 with CoV < 1 (1 wins); N = 256: 1.005× over 59 matrices with CoV ≥ 2 (26 wins), 0.795× over 22 with CoV < 1 (1 wins); N = 512: 0.941× over 57 matrices with CoV ≥ 2 (22 wins), 0.798× over 22 with CoV < 1 (1 wins). H6 fails at N = 512 (CoV ≥ 2 geomean 0.941×) (needs > 1 at CoV ≥ 2 for every N and ≤ 1.02 at CoV < 1). H8 fails: binning gets a median 0.32 of merge's gain (94 cells, CoV ≥ 2, N ≤ 32; holds if ≥ 0.5). [F30_decomp.png](figures/F30_decomp.png)
- **F31 · H7: crossover CoV from row split to merge path / binning.** Crossover CoV (smallest skew from which merge path or binning wins at every larger skew), range over densities: N = 16: 1–2 (6 of 6 densities); N = 32: 2–16 (6 of 6 densities); N = 64: 0.5–16 (4 of 6 densities); N = 128: 0.5–16 (4 of 6 densities); N = 256: 0.5–16 (3 of 6 densities); N = 512: 0.5–16 (3 of 6 densities). Median over all (N, d) with one: 4 (26 of 36). Cells show best row split ÷ tuned. [F31_crossover.png](figures/F31_crossover.png)
- **F33 · H3 matched: skew penalty on the GPU vs the CPU, same grid matrices.** Throughput normalized to each series' own CoV 0 cell, geomean over densities, at CoV 4 / CoV 16: N = 16 (GPU row split 0.40 / 0.31; GPU tuned (merge path / binning) 0.67 / 0.62; CPU static 0.80 / 0.83; CPU dynamic 0.80 / 0.82); N = 32 (GPU row split 0.77 / 0.67; GPU tuned (merge path / binning) 0.81 / 0.80; CPU static 0.88 / 0.85; CPU dynamic 0.90 / 0.90); N = 64 (GPU row split 0.85 / 0.72; GPU tuned (merge path / binning) 0.85 / 0.80; CPU static 1.02 / 0.95; CPU dynamic 1.00 / 0.96); N = 128 (GPU row split 0.85 / 0.71; GPU tuned (merge path / binning) 0.86 / 0.82; CPU static 0.98 / 0.92; CPU dynamic 0.99 / 0.94); N = 256 (GPU row split 0.88 / 0.76; GPU tuned (merge path / binning) 0.88 / 0.84; CPU static 0.97 / 0.87; CPU dynamic 0.97 / 0.90); N = 512 (GPU row split 0.91 / 0.79; GPU tuned (merge path / binning) 0.91 / 0.86; CPU static 0.97 / 0.86; CPU dynamic 0.98 / 0.90). H3 (the skew penalty is GPU-specific) holds at N = 16, 32, 64, 128, 256, 512 where GPU row split loses more than CPU dynamic at CoV 16 (ratio of normalized throughputs < 0.9), and merge path recovers 71% of the gap at N = 16, 60% of the gap at N = 32, 35% of the gap at N = 64, 51% of the gap at N = 128, 59% of the gap at N = 256, 71% of the gap at N = 512 (log scale). [F33_h3_matched.png](figures/F33_h3_matched.png)
## Tuning and ablations

- **F11 · How much does per-matrix tuning buy over the paper's fixed settings?** Tuning gains 1.81× [1.74, 1.89] over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max 20.93×. [F11_tuning_gain_ecdf.png](figures/F11_tuning_gain_ecdf.png)
- **F13 · Learned configuration selector: how close to the best configuration?** Held-out (27 matrices, 159 samples), geomean t_best ÷ t_chosen: selector 0.935, 5-NN baseline 0.920, traffic-model rule 0.772, paper default 0.831, best fixed 0.777, perfect choice within the 6-config portfolio 0.980. Leave-one-matrix-out: 0.939. Deployed model: 3-NN over a portfolio of up to 6 configs, chosen by leave-one-matrix-out CV on the training matrices only (best kNN 0.941, best tree 0.909).  Measured in the kernel launcher (X10/Y10), geomean t_tuned ÷ t_policy: learned selector 0.759 (n = 159, held-out); rulebook 0.851 (n = 159, held-out); auto 0.876 (n = 159, held-out). Against best cuSPARSE, geomean t_cusparse_best ÷ t_policy (kernel time across two runs: Y10 policy vs Y2 cuSPARSE): learned selector 0.98×; rulebook 1.10×; auto 1.14×. auto ran the merge path on 44% of its 160 rows. Rulebook constants (R1): beta = 3, nu = inf. Choosing costs 0.231 ms on the host (features + model, median; 0.24× one SpMM call), paid once per graph. [F13_selector.png](figures/F13_selector.png)
- **T9 · Held-out coarsening-factor rule (mean degree and CoV thresholds).** Geomean q = min over CF of t ÷ t_rule on the 27 held-out matrices (the selector's split), rule fitted per N on the training matrices; the best measured CF is 1 by definition. N = 512: fitted rule 0.995 (worst 0.95; CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2), fixed CF 2 0.966, best single CF on train (CF 1) 0.979; N = 16: fitted rule 1.000 (worst 1.00; CF = 1 if mean degree ≤ ∞ else 1; CF 1 if CoV > ∞), fixed CF 2 0.739, best single CF on train (CF 1) 1.000. All N in tables/T9_cf_rule.csv. [T9_cf_rule.csv](tables/T9_cf_rule.csv)

| N | rule | geomean_q | worst_q | n_heldout | parameters |
|---|---|---|---|---|---|
| 16 | fitted rule | 1.00 | 1.00 | 27 | CF = 1 if mean degree ≤ ∞ else 1; CF 1 if CoV > ∞ |
| 16 | fixed CF 2 (paper) | 0.74 | 0.44 | 27 |  |
| 16 | best single CF on train (CF 1) | 1.00 | 1.00 | 27 |  |
| 16 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 32 | fitted rule | 1.00 | 1.00 | 27 | CF = 1 if mean degree ≤ ∞ else 1; CF 1 if CoV > ∞ |
| 32 | fixed CF 2 (paper) | 0.74 | 0.47 | 27 |  |
| 32 | best single CF on train (CF 1) | 1.00 | 1.00 | 27 |  |
| 32 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 64 | fitted rule | 0.99 | 0.82 | 27 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 64 | fixed CF 2 (paper) | 0.84 | 0.58 | 27 |  |
| 64 | best single CF on train (CF 1) | 0.99 | 0.95 | 27 |  |
| 64 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 128 | fitted rule | 0.99 | 0.91 | 27 | CF = 1 if mean degree ≤ ∞ else 1; CF 1 if CoV > ∞ |
| 128 | fixed CF 2 (paper) | 0.88 | 0.64 | 27 |  |
| 128 | best single CF on train (CF 1) | 0.99 | 0.91 | 27 |  |
| 128 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 256 | fitted rule | 0.99 | 0.89 | 27 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 256 | fixed CF 2 (paper) | 0.94 | 0.76 | 27 |  |
| 256 | best single CF on train (CF 1) | 0.98 | 0.89 | 27 |  |
| 256 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 512 | fitted rule | 0.99 | 0.95 | 24 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 512 | fixed CF 2 (paper) | 0.97 | 0.83 | 24 |  |
| 512 | best single CF on train (CF 1) | 0.98 | 0.84 | 24 |  |
| 512 | best measured CF | 1.00 | 1.00 | 24 | per (matrix, N) oracle |

- **F12 · Ablations at N = 512: vector width, read-only path, row swizzle, long-row split, 64-wide tile.** Geomean at N = 512: vector loads 1.028×, read-only path 1.011×, row swizzle 0.927× (swizzle only re-runs each matrix's 3 fastest configs). Long-row split, on the 61 matrices where it ran: geomean 1.02×, best 1.79× (grid_d64_cov16). 64-wide tile on 115 matrices: geomean 0.97×, faster on 35 (best 1.11×). [F12_ablations.png](figures/F12_ablations.png)
- **T8 · What each optional knob is worth to the autotuner (best without ÷ best with).** As options the autotuner keeps only where they win, the knobs are worth (best without ÷ best with): row swizzle 1.030× at N = 16 (helps 18 matrices, max 1.45×), 1.001× at N = 512; long-row split 1.000× at N = 16 (helps 1 matrices, max 1.02×), 1.006× at N = 512; 64-wide tile 1.000× at N = 16 (helps 1 matrices, max 1.02×), 1.003× at N = 512; sub-warp rows 1.317× at N = 16 (helps 104 matrices, max 2.12×); merge path 1.173× at N = 16 (helps 59 matrices, max 2.92×), 1.031× at N = 512; row binning 1.002× at N = 16 (helps 4 matrices, max 1.11×), 1.000× at N = 512. F12's always-on ratios understate swizzle and split: they cost where they don't help and pay mostly at small N. [T8_option_value.csv](tables/T8_option_value.csv)
## Scaling

- **F9 · CPU strong scaling (course-required scaling plot).** N = 16, 32, 64, 128, 256, 512, omp dynamic 64. Speedup at 16 threads (Amdahl serial fraction s): amazon0312 6.2× (s=0.117); com-Amazon 5.9× (s=0.129); email-Enron 7.9× (s=0.070); grid_d128_cov0 5.6× (s=0.139); grid_d32_cov2 5.2× (s=0.157); grid_d64_cov1 5.3× (s=0.152); paper_er_m14_d10 10.6× (s=0.034); rmat_m18_d4 6.3× (s=0.110); web-BerkStan 6.2× (s=0.108); web-NotreDame 5.0× (s=0.166); wiki-RfA 9.9× (s=0.041); wiki-talk-temporal 4.7× (s=0.185). [F9_cpu_strong_scaling.png](figures/F9_cpu_strong_scaling.png)
- **F10 · Problem-size scaling (d = 16, CoV = 1).** At N = 512, tuned GFLOPS from M = 16384 to 1048576: 980 → 794 → 482 → 219. [F10_size_scaling.png](figures/F10_size_scaling.png)
- **F28 · GPU strong scaling: the same kernel on 8 to 36 SMs (green contexts)** — _skipped: no SM-partition rows (X15, bench_gpu --sm-counts)_
## Timing modes, energy, resources

- **F18 · L2 cliff: how much of the warm-cache speed survives a cold L2?** — _skipped: no cold-L2 rows (X4)_
- **F19 · Launch overhead: stream launches vs a CUDA graph** — _skipped: no CUDA-graph rows (X4)_
- **F20 · Energy efficiency (GFLOP per joule) by implementation.** ours-best vs best cuSPARSE: 1.14× the work per joule (705 (matrix, N)); board power 131 W median (max 210), SM clock 2745 MHz median (min 1935; calls ≥ 50 µs, shorter ones are too brief for NVML's clock sample); 2177 GPU rows saw a power/thermal slowdown reason. [F20_energy.png](figures/F20_energy.png)
- **T6 · Registers, occupancy and waves per kernel configuration.** 59 configurations: registers 32–76 per thread, theoretical occupancy 0.50–1.00. The per-(matrix, N) winners run at 1.00 median theoretical occupancy (22% of them below 0.75). [T6_resources.csv](tables/T6_resources.csv)
## Tuning and ablations

- **F22 · Preprocessing break-even: after how many calls does setup work pay off?** row swizzle (vs ours, unsorted): never faster in 68% of 591 cases, repaid within a 800-call GCN run in 32% (median 4 calls when it pays); long-row split (vs ours, unsplit): never faster in 42% of 381 cases, repaid within a 800-call GCN run in 55% (median 36 calls when it pays); cuSPARSE ALG3 (vs other cuSPARSE): never faster in 45% of 705 cases, repaid within a 800-call GCN run in 53% (median 20 calls when it pays); cuSPARSE ALG3 (vs ours, tuned): never faster in 94% of 705 cases, repaid within a 800-call GCN run in 4% (median 129 calls when it pays). [F22_breakeven.png](figures/F22_breakeven.png)
- **F26 · Small N: packing 2–4 rows into a warp (sub-warp mapping).** N = 16: best-of-both vs full-warp only 1.32× geomean (sub-warp wins on 88% of 118 matrices, max 2.12×); vs best cuSPARSE 1.15× → 1.51×; N = 32: best-of-both vs full-warp only 1.09× geomean (sub-warp wins on 64% of 118 matrices, max 1.65×); vs best cuSPARSE 1.18× → 1.28×. Short rows leave most of a 32-lane warp idle at small N; 16 or 8 lanes per row fill it. [F26_subwarp.png](figures/F26_subwarp.png)
## Cross-generation

- **F21 · Across five GPU generations: do the paper's claims hold? (N = 512)** — _skipped: needs rows from at least two GPU models (X13)_
## Locality

- **F25 · H5: does vertex order matter on a big-L2 GPU?** — _skipped: no relabeled matrices measured (X14)_
## Precision

- **F27 · Half-precision features: fp16 B and C, fp32 accumulation** — _skipped: no fp16 rows (X17, bench_gpu --precision f16)_
## CPU variants

- **T3 · CPU variants at N = 512, 16 threads.** 16-thread speedup over serial: geomean 6.7×. MKL vs best OpenMP: 0.77×. Blocking vs row-parallel: 0.86×. AVX2 and scalar vs AVX-512: 0.98× / 0.43×. [T3_cpu_variants.csv](tables/T3_cpu_variants.csv)
## End to end (PyTorch)

- **T5 · End to end: 2-layer GCN training epoch and aggregation time (PyTorch op).** Training epoch vs torch.sparse (cuSPARSE, incl. its backward): geomean 2.06× faster (max 7.78× on grid_d16_cov1, hidden 16); aggregation alone 1.41×; selector vs paper config on aggregation 1.14× (max 2.07×). Features and labels are random with the real datasets' dimensions. [T5_gcn.csv](tables/T5_gcn.csv)
- **F29 · Max aggregation (GraphSAGE max-pool): our kernel vs PyTorch gather + scatter_reduce(amax).** Max aggregation vs PyTorch's gather + scatter_reduce(amax): geomean 6.75× faster over 17 (graph, N), max 15.30× (pubmed, N = 256). PyTorch materialises one message per edge (nnz × N floats); our kernel keeps the running max in registers, so its extra memory is only the output (geomean 10× less); the baseline ran out of memory on 1 (graph, N). cuSPARSE has no max-SpMM, so this is the baseline a GNN library would use. A training step (forward + backward to X) is 7.79× faster (geomean over 15): our backward re-finds each maximum's edge instead of storing per-edge messages. [F29_maxagg.png](figures/F29_maxagg.png)
## Profiling

- **F23 · An analytical traffic model: load sectors exactly, DRAM from the B column slice.** Predicted global-load sectors match Nsight Compute on 331 profiled calls of our and the authors' kernels (median error 0.00%, max 0.00%), from the matrix structure alone. DRAM reads are 1.52× the compulsory minimum when the B column slice fits in L2 (187 calls) and 3.67× when it does not (144): the column blocking is an implicit L2 tiling of B, and coarsening (larger CF) widens the slice. [F23_traffic_model.png](figures/F23_traffic_model.png)
- **F24 · Warp timelines: where the load imbalance is, and what row swizzle does to it.** 56 traced kernels. In the most imbalanced one of at least 100 µs (wiki-Talk, 24.57 ms), 90% of the kernel is a tail after half the SMs have finished; row swizzle leaves 87% and runs 1.24× as fast. Its longest row (100022 nonzeros) is one warp's work and alone takes 100% of the swizzled kernel: no row order fixes that, only splitting long rows. Median tail: 14% unsorted, 1% swizzled. [F24_warp_timelines.png](figures/F24_warp_timelines.png)
- **F24b · Row split vs merge path, per SM.** 6 matrices traced with both kernels. wiki-Talk (N = 128): rows 14819 µs with a 85% tail, merge path 8475 µs with a 0% tail, 3.3% of merge warp time in the fix-up; grid_d16_cov4 (N = 128): rows 2200 µs with a 66% tail, merge path 765 µs with a 1% tail, 4.0% of merge warp time in the fix-up; cora (N = 128): rows 5 µs with a 16% tail, merge path 9 µs with a 5% tail, 19.0% of merge warp time in the fix-up. [F24b_row_vs_merge_timelines.png](figures/F24b_row_vs_merge_timelines.png)
- **F14 · Roofline: where each kernel sits (Nsight Compute, base clocks).** 1095 profiled calls; median arithmetic intensity 1.22 flop per DRAM byte (0.5 if every B read hit DRAM). Median DRAM bandwidth 238 GB/s, max 423 of 448. [F14_roofline.png](figures/F14_roofline.png)
- **F15 · Why warps wait: stall reasons per variant.** Dominant stall on amazon0601 at N = 512: long scoreboard (memory-latency bound, as expected for SpMM). [F15_stalls.png](figures/F15_stalls.png)
## Measurement quality

- **F17 · Measurement noise: trial-to-trial coefficient of variation.** 444 of 78132 measurements have CV > 5% (flagged for re-runs); GPU median CV 0.07%. [F17_noise.png](figures/F17_noise.png)

## Context from later ARC runs (Nov 11–16)

Hand-written; `analyze.py` appends this file to SUMMARY.md, so it survives regeneration. These runs are not part of the data above. Each note says which items above it changes or explains.

- **CPU rows above already use the `+pk4` default (D-180).**
  - Y7 and Y8 are the re-runs after short-row packing became the default (jobs 337606/7, commit 815b54f).
  - Every run also times the old path as `+pk0`. Packing is 12–16% faster at N = 16 / 32 and unchanged above.
  - Our best ÷ MKL by N, 16 … 512: 1.10, 0.91, 0.72, 0.73, 0.75, 0.76.

- **Why our kernel beats the authors' at the same settings (D-181; `results/raw/D181`, 5060 Ti, 8 matrices).**
  - This explains the "ours / authors, same cfg" column of T1 and F4. Both are empty here because nov2026 did not run the legacy kernels; the first campaign's X1 measured 1.2–1.76×.
  - The gap is three lines in the authors' source that stop nvcc from overlapping B loads, not a better algorithm on our side:
    - a two-exit loop bound;
    - the last column block always sent to the checked path;
    - a bounds branch per nonzero.
  - Fixing them in a copy of their kernel (outputs bit-identical to ours) takes authors ÷ ours as follows:
    - CF 1: 1.80 → 1.08.
    - CF 2: 0.96–0.97 at N ≥ 64, and 0.90 / 0.92 at N = 16 / 32.
  - Slides: `report/slides/codegen_gap.md`.

- **The authors' kernel only falls behind on Blackwell (D-182; `results/raw/D181_4060ti`, SASS of the same binary on all five GPUs, X13).**
  - nvcc 12.9 unrolls their loop for sm_61–sm_89, with 68 B loads in SASS, but not for sm_120, with 8.
  - On the same binary over 20 matrices, authors ÷ ours is 0.82–1.00 on Pascal through Ada. On the 5060 Ti it is 2.05 / 1.98 (CF 1 / CF 2) at N = 16 and 1.47 / 1.21 at N = 512.
  - On the 4060 Ti the three fixes are no-ops (0.91–0.95).
  - Consequences for the items above:
    - "CRC fails on Blackwell" is a code-generation effect. Authors' CRC ÷ naive is 1.35 on the 5060 Ti; ours is 0.92. F5 uses our CRC, so it is unaffected.
    - The authors' CF 2 vs cuSPARSE on the 5060 Ti is 0.94×, against 1.14× for our kernel at the same settings. A failed reproduction of the paper's speedup on this GPU is mostly this compiler effect.
    - T2's large-L2 explanation is withdrawn: the 4060 Ti has the same 32 MB L2 and shows no gap.
    - F21's caption (cross-generation, skipped here) should mention code generation.

- **CPU ceilings on the EPYC 9115 (D-183; `results/raw/STREAM`, job 342269).**
  - STREAM-style triad is 125 GB/s at 16 threads. FMA peak is 3.62 TFLOP/s fp32 and 1.83 TFLOP/s fp64. One core gets 48 GB/s.
  - Bandwidth is capped per CCD at about 63 GB/s: with `OMP_PROC_BIND=close`, 2–8 threads share one CCD and stay at 66–73 GB/s.
  - **This changes how F9 reads.** The Y8 runs use close binding. Their speedup curve flattens from 4 to 8 threads, then jumps from 8 to 16 when the second CCD's link comes in. Geomean speedup at N = 512: 1.91, 3.05, 3.85, 6.35 at 2, 4, 8, 16 threads. At N = 128: 1.93, 3.28, 4.37, 7.14.
  - So F9's Amdahl serial fractions (0.03–0.19) mostly measure the CCD bandwidth step, not serial code. Fitting Amdahl's law to a bandwidth-bound curve misattributes the loss.
  - **The CPU roofline** (`report/slides/fig/cpu_roofline.png`, Y7, 523 (matrix, N) with working set > 32 MB L3) gives this geomean share of the attainable roof at N = 16 … 512:

    | kernel | 16 | 32 | 64 | 128 | 256 | 512 |
    |---|---|---|---|---|---|---|
    | ours | 0.61 | 0.43 | 0.34 | 0.27 | 0.27 | 0.27 |
    | MKL | 0.74 | 0.37 | 0.24 | 0.20 | 0.20 | 0.21 |

    The roof uses compulsory traffic.
  - Effective bandwidth falls from 77 to 34 GB/s (ours) and from 92 to 26 GB/s (MKL). Real traffic is about 4× compulsory, so the large-N limit is reuse of B, not DRAM bandwidth or FMA throughput.
  - This frames F8: the GPU has 448 ÷ 125 ≈ 3.6× the CPU's bandwidth, and it is 4.8× faster at N = 512.

- **Still not run with the final kernels:**
  - F18, F19, F21, F25, F27 and F28 (skipped above). Only the X-campaign versions exist.
  - MKL has only been profiled with counters. We have not recorded which MKL routine runs or where its time goes (`perf record`, `MKL_VERBOSE`).
