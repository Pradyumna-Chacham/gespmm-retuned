# Analysis summary

Generated 2026-11-28 11:18 by `scripts/analysis/analyze.py`.

## Data coverage

| experiment | backend | rows | timed and valid | matrices | not ok (status) |
|---|---|---|---|---|---|
| FS | gpu | 126701 | 125620 | 118 | 1081 |
| H1 | gpu | 36040 | 36006 | 118 | 34 |
| fin_F25 | gpu | 7497 | 7497 | 15 | 0 |
| fin_F28 | gpu | 1451 | 1434 | 8 | 17 |

Profiled (Nsight Compute): 18 matrices, 1054 variant calls.

Wrong results: **0**

## Provenance

- **commits:** `ac54bb447c4d` (171689)
- **run ids:** `20261127-133602-c4-494512` (1118), `20261127-144300-c8-3365599` (1114), `20261127-150036-c58-1987052` (1114), `20261127-140053-c53-2070500` (1110), `20261127-150050-c51-4130594` (1108), `20261127-145650-c8-3366424` (1106), `20261127-150815-c51-4158106` (1106), `20261127-144338-c52-3141306` (1102), `20261127-151714-c50-3375384` (1102), `20261127-141858-c52-3139474` (1100), `20261127-151124-c51-4158862` (1100), `20261127-143422-c4-503740` (1098)
- **devices:** `NVIDIA GeForce RTX 5060 Ti` (171689)
- **hosts:** `c7` (26886), `c5` (23767), `c52` (19461), `c51` (17313), `c53` (16854), `c50` (14601), `c58` (14108), `c4` (12403), `c9` (10278), `c8` (9260), `c10` (6758)

## Reproduction

- **T1 · Geometric-mean speedups by N (Table VII analogue).** At N = 512: tuned vs best cuSPARSE 1.58× [1.49, 1.68] over 116 matrices with both timings (116 listed); the authors' CF 2 kernel vs best cuSPARSE 0.91× [0.83, 0.98] (paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L 112/1/3. Tuned includes merge path and binning; row split alone: 1.53× [1.43, 1.63]. [T1_speedups.csv](tables/T1_speedups.csv)

| N | matrices | pairs | tuned / cuSPARSE-best | authors CF2 / cuSPARSE-best | tuned / authors CF2 | ours / authors, same cfg | tuned (row split only) / cuSPARSE-best | W/T/L vs cuSPARSE | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 118 | 118 | 1.52× [1.43, 1.61] | 0.27× [0.23, 0.31] | 5.63× [4.83, 6.62] | 2.06× [1.95, 2.17] | 1.14× [1.05, 1.24] | 99/3/16 | 2.02e-17 |
| 32 | 118 | 118 | 1.27× [1.23, 1.32] | 0.33× [0.28, 0.39] | 3.83× [3.28, 4.52] | 1.91× [1.81, 2.01] | 1.10× [1.03, 1.17] | 103/3/12 | 3.59e-17 |
| 64 | 118 | 118 | 1.37× [1.31, 1.43] | 0.48× [0.41, 0.56] | 2.85× [2.46, 3.34] | 1.56× [1.46, 1.68] | 1.26× [1.19, 1.34] | 108/2/8 | 8.21e-20 |
| 128 | 118 | 118 | 1.53× [1.45, 1.62] | 0.63× [0.54, 0.71] | 2.44× [2.14, 2.80] | 1.46× [1.37, 1.56] | 1.40× [1.30, 1.51] | 116/1/1 | 4.43e-21 |
| 256 | 118 | 118 | 1.58× [1.49, 1.67] | 0.78× [0.70, 0.87] | 2.02× [1.82, 2.25] | 1.34× [1.27, 1.42] | 1.48× [1.38, 1.59] | 116/0/2 | 5.43e-21 |
| 512 | 116 | 116 | 1.58× [1.49, 1.68] | 0.91× [0.83, 0.98] | 1.75× [1.62, 1.89] | 1.24× [1.19, 1.30] | 1.53× [1.43, 1.63] | 112/1/3 | 2.81e-20 |

- **F1 · GFLOPS per matrix: authors' CF 2 vs ours tuned vs best cuSPARSE.** At N = 512, the tuned kernel beats the best cuSPARSE algorithm on 113 of 116 matrices with both timings (strict, ratio > 1); with T1's noise band: 112/1/3 (W/T/L). Bars sorted by mean degree, top = sparsest. [F1_gflops_per_matrix.png](figures/F1_gflops_per_matrix.png)
- **F3 · Which coarsening factor wins (the paper fixed CF = 2; its Fig. 9).** Best CF across all (matrix, N): CF 1 ×370, CF 2 ×327, CF 4 ×6, CF 8 ×3. [F3_best_cf_counts.png](figures/F3_best_cf_counts.png)
- **F4 · Same algorithm, same settings: authors' code vs our implementation.** Geomean of ours ÷ authors at identical settings (all N): Alg. 1 1.23×, CF 1 1.87×, CF 2 1.57×, CF 4 1.67×, CF 8 1.32×. Differences are implementation, not algorithm. [F4_authors_vs_ours_same_config.png](figures/F4_authors_vs_ours_same_config.png)
- **T2 · Nsight Compute counters (Tables V/VI analogue).** 18 matrices profiled. [T2_ncu_counters.csv](tables/T2_ncu_counters.csv)
## Hypotheses

- **F5 · H1: does CRC pay off only for long rows?** Spearman rank correlation of CRC's speedup with tile fill: N=32: ρ=0.36 (p=5.9e-05, n=118); N=128: ρ=0.48 (p=5.3e-08, n=118); N=512: ρ=0.56 (p=4.8e-11, n=116). H1 predicts ρ > 0.8. H1 not supported: ρ < 0.8 at every N. [F5_H1_crc_vs_degree.png](figures/F5_H1_crc_vs_degree.png)
- **F6 · H2: best coarsening factor over the density × skew grid.** 42 of 42 grid cells measured. Cells by best CF, and Spearman ρ(CoV, best CF) pooled over cells: N = 16: CF 1: 17, CF 2: 25; ρ = 0.34 (p = 0.028); N = 32: CF 1: 30, CF 2: 12; ρ = -0.05 (p = 0.74); N = 64: CF 1: 42; ρ undefined (constant); N = 128: CF 1: 42; ρ undefined (constant); N = 256: CF 1: 42; ρ undefined (constant); N = 512: CF 1: 42; ρ undefined (constant). H2 predicts ρ < 0. H2 not supported (best CF is 1 in all cells at N = 64, 128, 256, 512; mixed at N = 16, 32). [F6_H2_best_cf_heatmap.png](figures/F6_H2_best_cf_heatmap.png)
- **F7 · H3: is the skew penalty specific to the GPU?** At N = 512, the GPU's advantage over cuSPARSE vs skew: Spearman ρ = -0.32 (n = 116). Lowest: email-Eu-core (CoV 1.3) at 0.82×; swizzle is the best choice on 30 of 115 matrices. [F7_H3_skew.png](figures/F7_H3_skew.png)
- **F8 · H4: does the CPU close the gap at small N?** — _skipped: needs both CPU and GPU rows_
- **F30 · H6 / H8: merge path and row binning vs the best row split, by skew.** Geomean of best row split ÷ best merge path, per N: N = 16: 1.711× over 59 matrices with CoV ≥ 2 (53 wins), 0.774× over 22 with CoV < 1 (0 wins); N = 32: 1.265× over 59 matrices with CoV ≥ 2 (41 wins), 0.807× over 22 with CoV < 1 (0 wins); N = 64: 1.004× over 59 matrices with CoV ≥ 2 (29 wins), 0.721× over 22 with CoV < 1 (1 wins); N = 128: 1.060× over 59 matrices with CoV ≥ 2 (30 wins), 0.790× over 22 with CoV < 1 (2 wins); N = 256: 1.004× over 59 matrices with CoV ≥ 2 (25 wins), 0.795× over 22 with CoV < 1 (1 wins); N = 512: 0.950× over 57 matrices with CoV ≥ 2 (23 wins), 0.796× over 22 with CoV < 1 (2 wins). H6 fails at N = 512 (CoV ≥ 2 geomean 0.950×) (needs > 1 at CoV ≥ 2 for every N and ≤ 1.02 at CoV < 1). H8 fails: binning gets a median 0.38 of merge's gain (94 cells, CoV ≥ 2, N ≤ 32; holds if ≥ 0.5). [F30_decomp.png](figures/F30_decomp.png)
- **F31 · H7: crossover CoV from row split to merge path / binning.** Crossover CoV (smallest skew from which merge path or binning wins at every larger skew), range over densities: N = 16: 1–2 (6 of 6 densities); N = 32: 2–8 (6 of 6 densities); N = 64: 2–16 (4 of 6 densities); N = 128: 0.5–16 (4 of 6 densities); N = 256: 0.5–16 (4 of 6 densities); N = 512: 0.5–16 (4 of 6 densities). Median over all (N, d) with one: 4 (28 of 36). Cells show best row split ÷ tuned. [F31_crossover.png](figures/F31_crossover.png)
- **F33 · H3 matched: skew penalty on the GPU vs the CPU, same grid matrices** — _skipped: needs grid matrices with GPU row-split / tuned and CPU static / dynamic rows_
## Tuning and ablations

- **F11 · How much does per-matrix tuning buy over the paper's fixed settings?** Tuning gains 1.82× [1.74, 1.90] over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max 21.29×. [F11_tuning_gain_ecdf.png](figures/F11_tuning_gain_ecdf.png)
- **F13 · Learned configuration selector: how close to the best configuration?** Held-out (27 matrices, 159 samples), geomean t_best ÷ t_chosen: selector 0.863, 5-NN baseline 0.792, traffic-model rule 0.632, paper default 0.680, best fixed 0.636, perfect choice within the 10-config portfolio 0.939. Leave-one-matrix-out: 0.913. Deployed model: 5-NN over a portfolio of up to 10 configs, chosen by leave-one-matrix-out CV on the training matrices only (best kNN 0.911, best tree nan).  Choosing costs 0.190 ms on the host (features + model, median; 0.20× one SpMM call), paid once per graph. [F13_selector.png](figures/F13_selector.png)
- **T9 · Held-out coarsening-factor rule (mean degree and CoV thresholds).** Geomean q = min over CF of t ÷ t_rule on the 27 held-out matrices (the selector's split), rule fitted per N on the training matrices; the best measured CF is 1 by definition. N = 512: fitted rule 0.996 (worst 0.96; CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2), fixed CF 2 0.971, best single CF on train (CF 1) 0.982; N = 16: fitted rule 1.000 (worst 1.00; CF = 1 if mean degree ≤ ∞ else 1; CF 1 if CoV > ∞), fixed CF 2 0.737, best single CF on train (CF 1) 1.000. All N in tables/T9_cf_rule.csv. [T9_cf_rule.csv](tables/T9_cf_rule.csv)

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
| 64 | fitted rule | 0.99 | 0.83 | 27 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 64 | fixed CF 2 (paper) | 0.84 | 0.58 | 27 |  |
| 64 | best single CF on train (CF 1) | 0.99 | 0.95 | 27 |  |
| 64 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 128 | fitted rule | 0.99 | 0.90 | 27 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 128 | fixed CF 2 (paper) | 0.88 | 0.64 | 27 |  |
| 128 | best single CF on train (CF 1) | 0.99 | 0.92 | 27 |  |
| 128 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 256 | fitted rule | 0.99 | 0.88 | 27 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 256 | fixed CF 2 (paper) | 0.94 | 0.75 | 27 |  |
| 256 | best single CF on train (CF 1) | 0.98 | 0.88 | 27 |  |
| 256 | best measured CF | 1.00 | 1.00 | 27 | per (matrix, N) oracle |
| 512 | fitted rule | 1.00 | 0.96 | 25 | CF = 2 if mean degree ≤ 4 else 1; CF 1 if CoV > 2 |
| 512 | fixed CF 2 (paper) | 0.97 | 0.84 | 25 |  |
| 512 | best single CF on train (CF 1) | 0.98 | 0.85 | 25 |  |
| 512 | best measured CF | 1.00 | 1.00 | 25 | per (matrix, N) oracle |

- **F12 · Ablations at N = 512: vector width, read-only path, row swizzle, long-row split, 64-wide tile.** Geomean at N = 512: vector loads 1.028×, read-only path 1.006×, row swizzle 0.926× (swizzle only re-runs each matrix's 3 fastest configs). Long-row split, on the 61 matrices where it ran: geomean 1.02×, best 1.70× (grid_d64_cov16). 64-wide tile on 115 matrices: geomean 0.97×, faster on 38 (best 1.03×). [F12_ablations.png](figures/F12_ablations.png)
- **T8 · What each optional knob is worth to the autotuner (best without ÷ best with).** As options the autotuner keeps only where they win, the knobs are worth (best without ÷ best with): row swizzle 1.030× at N = 16 (helps 21 matrices, max 1.44×), 1.001× at N = 512; long-row split 1.000× at N = 16 (helps 1 matrices, max 1.02×), 1.003× at N = 512; 64-wide tile 1.000× at N = 16 (helps 2 matrices, max 1.02×), 1.003× at N = 512; sub-warp rows 1.315× at N = 16 (helps 104 matrices, max 2.15×); merge path 1.172× at N = 16 (helps 57 matrices, max 2.92×), 1.032× at N = 512; row binning 1.002× at N = 16 (helps 4 matrices, max 1.11×), 1.001× at N = 512. F12's always-on ratios understate swizzle and split: they cost where they don't help and pay mostly at small N. [T8_option_value.csv](tables/T8_option_value.csv)
## Scaling

- **F9 · CPU strong scaling (course-required scaling plot)** — _skipped: needs a thread sweep (X8)_
- **F10 · Problem-size scaling (d = 16, CoV = 1).** At N = 512, tuned GFLOPS from M = 16384 to 1048576: 1002 → 816 → 487 → 218. [F10_size_scaling.png](figures/F10_size_scaling.png)
- **F28 · GPU strong scaling: the same kernel on 8 to 36 SMs (green contexts).** From 8 to 36 SMs our best kernel speeds up 2.92× (geomean over 9 (matrix, N); linear would be 4.5×, 65% parallel efficiency), reaching 90% of its full-GPU speed at 32 SMs; cuSPARSE speeds up only 1.71× and flattens early. Ours vs cuSPARSE goes from 0.88× at 8 SMs to 1.54× at 36: cuSPARSE reaches its limit with few SMs, our kernel needs many resident warps to hide memory latency, so it gains from every SM. The GPU counterpart of the CPU thread-scaling plot (F9). [F28_sm_scaling.png](figures/F28_sm_scaling.png)
## Timing modes, energy, resources

- **F18 · L2 cliff: how much of the warm-cache speed survives a cold L2?** When B fits in L2 a cold start costs 1.26× (geomean, 23444 calls); when B is > 4× L2 1.00× (24005 calls). Ours-best vs best cuSPARSE: 1.48× warm, 1.46× cold. [F18_l2_cliff.png](figures/F18_l2_cliff.png)
- **F19 · Launch overhead: stream launches vs a CUDA graph.** Back-to-back stream launches cost 0.14 µs more per call than graph replay (median over 12002 calls); for kernels under 20 µs that is 1.2% of the time (868 calls). [F19_launch_overhead.png](figures/F19_launch_overhead.png)
- **F20 · Energy efficiency (GFLOP per joule) by implementation.** ours-best vs best cuSPARSE: 1.11× the work per joule (706 (matrix, N)); board power 125 W median (max 206), SM clock 2737 MHz median (min 2077; calls ≥ 50 µs, shorter ones are too brief for NVML's clock sample); 2510 GPU rows saw a power/thermal slowdown reason. [F20_energy.png](figures/F20_energy.png)
- **T6 · Registers, occupancy and waves per kernel configuration.** 64 configurations: registers 24–76 per thread, theoretical occupancy 0.50–1.00. The per-(matrix, N) winners run at 1.00 median theoretical occupancy (24% of them below 0.75). [T6_resources.csv](tables/T6_resources.csv)
## Tuning and ablations

- **F22 · Preprocessing break-even: after how many calls does setup work pay off?** row swizzle (vs ours, unsorted): never faster in 69% of 590 cases, repaid within a 800-call GCN run in 31% (median 3 calls when it pays); long-row split (vs ours, unsplit): never faster in 42% of 381 cases, repaid within a 800-call GCN run in 56% (median 36 calls when it pays); cuSPARSE ALG3 (vs other cuSPARSE): never faster in 46% of 706 cases, repaid within a 800-call GCN run in 53% (median 20 calls when it pays); cuSPARSE ALG3 (vs ours, tuned): never faster in 95% of 706 cases, repaid within a 800-call GCN run in 4% (median 128 calls when it pays). [F22_breakeven.png](figures/F22_breakeven.png)
- **F26 · Small N: packing 2–4 rows into a warp (sub-warp mapping).** N = 16: best-of-both vs full-warp only 1.32× geomean (sub-warp wins on 88% of 118 matrices, max 2.15×); vs best cuSPARSE 1.15× → 1.52×; N = 32: best-of-both vs full-warp only 1.09× geomean (sub-warp wins on 64% of 118 matrices, max 1.66×); vs best cuSPARSE 1.17× → 1.27×. Short rows leave most of a 32-lane warp idle at small N; 16 or 8 lanes per row fill it. [F26_subwarp.png](figures/F26_subwarp.png)
## Cross-generation

- **F21 · Across five GPU generations: do the paper's claims hold? (N = 512)** — _skipped: needs rows from at least two GPU models (X13)_
## Locality

- **F25 · H5: does vertex order matter on a big-L2 GPU?** 15 graphs, geomean speedup over the original numbering at N = 512 — random: ours 0.88×, cuSPARSE 0.90×; degree: ours 0.95×, cuSPARSE 0.97×; rcm: ours 1.01×, cuSPARSE 1.00×. Speedup vs change in 32-row B reuse: Spearman ρ = 0.61 (n = 45). [F25_locality.png](figures/F25_locality.png)
## Precision

- **F27 · Half-precision features: fp16 / bf16 B and C, fp32 accumulation.** fp16 at N = 512 over 20 matrices: our kernel 1.74× faster than fp32 (cuSPARSE 2.05×), ours vs best cuSPARSE in fp16 1.28×; all 4284 of 4284 fp16 rows valid; bf16 at N = 512 over 20 matrices: our kernel 1.65× faster than fp32 (cuSPARSE 2.04×), ours vs best cuSPARSE in bf16 1.22×; all 4282 of 4282 bf16 rows valid. Half of B's bytes is the whole gain on a bandwidth-bound kernel. Validation is against the rounded B with tolerance 1.5e-3·Σ|a·b| on top of the fp32 bound (rounding of C and, for cuSPARSE, of A); the per-row max relative error is not a useful accuracy measure here (outputs near zero underflow). [F27_fp16.png](figures/F27_fp16.png) [F27_bf16.png](figures/F27_bf16.png)
## CPU variants

- **T3 · CPU variants at N = 512, 16 threads** — _skipped: no CPU rows at N = 512_
## End to end (PyTorch)

- **T5 · End to end: 2-layer GCN training epoch and aggregation time (PyTorch op)** — _skipped: no torch_gcn results (X11)_
- **F29 · Max aggregation (GraphSAGE max-pool): our kernel vs PyTorch gather + scatter_reduce(amax)** — _skipped: no maxagg results (X11)_
## Profiling

- **F23 · An analytical traffic model: load sectors exactly, DRAM from the B column slice.** Predicted global-load sectors match Nsight Compute on 331 profiled calls of our and the authors' kernels (median error 0.00%, max 0.00%), from the matrix structure alone. DRAM reads are 1.50× the compulsory minimum when the B column slice fits in L2 (189 calls) and 3.69× when it does not (142): the column blocking is an implicit L2 tiling of B, and coarsening (larger CF) widens the slice. [F23_traffic_model.png](figures/F23_traffic_model.png)
- **F24 · Warp timelines: where the load imbalance is, and what row swizzle does to it.** 56 traced kernels. In the most imbalanced one of at least 100 µs (wiki-Talk, 24.57 ms), 90% of the kernel is a tail after half the SMs have finished; row swizzle leaves 87% and runs 1.24× as fast. Its longest row (100022 nonzeros) is one warp's work and alone takes 100% of the swizzled kernel: no row order fixes that, only splitting long rows. Median tail: 14% unsorted, 1% swizzled. [F24_warp_timelines.png](figures/F24_warp_timelines.png)
- **F24b · Row split vs merge path, per SM.** 6 matrices traced with both kernels. wiki-Talk (N = 128): rows 14819 µs with a 85% tail, merge path 8475 µs with a 0% tail, 3.3% of merge warp time in the fix-up; grid_d16_cov4 (N = 128): rows 2200 µs with a 66% tail, merge path 765 µs with a 1% tail, 4.0% of merge warp time in the fix-up; cora (N = 128): rows 5 µs with a 16% tail, merge path 9 µs with a 5% tail, 19.0% of merge warp time in the fix-up. [F24b_row_vs_merge_timelines.png](figures/F24b_row_vs_merge_timelines.png)
- **F14 · Roofline: where each kernel sits (Nsight Compute, base clocks).** 1054 profiled calls; median arithmetic intensity 1.22 flop per DRAM byte (0.5 if every B read hit DRAM). Median DRAM bandwidth 236 GB/s, max 423 of 427 measured (G5 read-only, D-187; spec 448). [F14_roofline.png](figures/F14_roofline.png)
- **F15 · Why warps wait: stall reasons per variant.** Dominant stall on amazon0601 at N = 512: long scoreboard (memory-latency bound, as expected for SpMM). [F15_stalls.png](figures/F15_stalls.png)
## Measurement quality

- **F17 · Measurement noise: trial-to-trial coefficient of variation.** 243 of 170557 measurements have CV > 5% (flagged for re-runs); GPU median CV 0.08%. [F17_noise.png](figures/F17_noise.png)
