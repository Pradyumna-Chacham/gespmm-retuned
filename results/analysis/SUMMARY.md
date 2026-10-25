# Analysis summary

Generated 2026-10-24 21:40 by `scripts/analysis/analyze.py`.

## Data coverage

| experiment | backend | rows | timed and valid | matrices | not ok (status) |
|---|---|---|---|---|---|
| X1 | gpu | 8904 | 8876 | 106 | 28 |
| X10 | gpu | 162 | 160 | 27 | 2 |
| X12_r1 | gpu | 1680 | 1680 | 20 | 0 |
| X12_r2 | gpu | 1680 | 1680 | 20 | 0 |
| X12_r3 | gpu | 1680 | 1680 | 20 | 0 |
| X14 | gpu | 4497 | 4497 | 15 | 0 |
| X15 | gpu | 776 | 768 | 8 | 8 |
| X16 | gpu | 21 | 0 | 6 | 0 |
| X2 | gpu | 31523 | 31268 | 106 | 255 |
| X4 | gpu | 19616 | 19596 | 106 | 20 |
| X7 | cpu | 9328 | 9328 | 106 | 0 |
| X8 | cpu | 1512 | 1512 | 12 | 0 |

Profiled (Nsight Compute): 18 matrices, 966 variant calls.

Wrong results: **0**

## Provenance

- **commits:** `c2f025a0e19d` (68697), `7343bed70cec-dirty` (10840), `c2f025a0e19d-dirty` (1680), `7343bed70cec` (162)
- **run ids:** `fb2026` (81379)
- **devices:** `NVIDIA GeForce RTX 5060 Ti` (70539), `AMD EPYC 9115 16-Core Processor` (10840)
- **hosts:** `c9` (65929), `c58` (8394), `c8` (7056)
- ⚠ 12520 rows come from uncommitted code (`-dirty`); final runs must use a clean, tagged build.

## Reproduction

- **T1 · Geometric-mean speedups by N (Table VII analogue).** At N = 512: tuned vs best cuSPARSE 1.50× [1.41, 1.60]; the authors' CF 2 kernel vs best cuSPARSE 0.95× [0.86, 1.03] (paper, Pascal/Turing vs csrmm2: 1.37–1.43×). W/T/L 93/0/11. [T1_speedups.csv](tables/T1_speedups.csv)

| N | matrices | tuned / cuSPARSE-best | authors CF2 / cuSPARSE-best | tuned / authors CF2 | ours / authors, same cfg | W/T/L vs cuSPARSE | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| 16 | 106 | 1.19× [1.09, 1.30] | 0.31× [0.27, 0.36] | 3.83× [3.52, 4.20] | 1.99× [1.88, 2.10] | 72/1/33 | 6.56e-05 |
| 32 | 106 | 1.12× [1.05, 1.19] | 0.39× [0.33, 0.45] | 2.90× [2.60, 3.25] | 1.85× [1.75, 1.96] | 76/2/28 | 9.11e-05 |
| 64 | 106 | 1.27× [1.19, 1.35] | 0.55× [0.47, 0.64] | 2.30× [2.05, 2.60] | 1.51× [1.41, 1.63] | 88/0/18 | 4.31e-10 |
| 128 | 106 | 1.38× [1.28, 1.49] | 0.69× [0.59, 0.79] | 2.01× [1.83, 2.22] | 1.40× [1.31, 1.50] | 91/1/14 | 4.52e-12 |
| 256 | 106 | 1.46× [1.36, 1.57] | 0.84× [0.74, 0.93] | 1.75× [1.62, 1.89] | 1.29× [1.22, 1.37] | 94/0/12 | 9.04e-15 |
| 512 | 104 | 1.50× [1.41, 1.60] | 0.95× [0.86, 1.03] | 1.58× [1.49, 1.68] | 1.21× [1.16, 1.27] | 93/0/11 | 2.58e-16 |

- **F1 · GFLOPS per matrix: authors' CF 2 vs ours tuned vs best cuSPARSE.** At N = 512, the tuned kernel beats the best cuSPARSE algorithm on 93 of 104 matrices (sorted by mean degree, top = sparsest). [F1_gflops_per_matrix.png](figures/F1_gflops_per_matrix.png)
- **F3 · Which coarsening factor wins (the paper fixed CF = 2; its Fig. 9).** Best CF across all (matrix, N): CF 1 ×394, CF 2 ×228, CF 4 ×9, CF 8 ×3. [F3_best_cf_counts.png](figures/F3_best_cf_counts.png)
- **F4 · Same algorithm, same settings: authors' code vs our implementation.** Geomean of ours ÷ authors at identical settings (all N): Alg. 1 1.20×, CF 1 1.76×, CF 2 1.52×, CF 4 1.60×, CF 8 1.28×. Differences are implementation, not algorithm. [F4_authors_vs_ours_same_config.png](figures/F4_authors_vs_ours_same_config.png)
- **T2 · Nsight Compute counters (Tables V/VI analogue).** amazon0601, N = 512: CRC cuts global-load sectors 1.33× and moves load efficiency 69% → 91% (paper, Pascal: 2.4×, 69% → 92%). Over 17 profiled matrices at N = 512 the authors' CRC kernel is 1.40× slower than their naive one here, although it loads 0.75× the global sectors and the same DRAM bytes (1.00×): it executes 1.62× the instructions (shared-memory staging, syncs, 73098 bank conflicts median), while the naive kernel's repeated sparse-row loads already hit in L1 (29% vs 8%). The cache does on this GPU what CRC does by hand. [T2_ncu_counters.csv](tables/T2_ncu_counters.csv)
## Hypotheses

- **F5 · H1: does CRC pay off only for long rows?** Spearman rank correlation of CRC's speedup with tile fill: N=32: ρ=0.25 (p=0.0092, n=106); N=128: ρ=0.35 (p=0.00022, n=106); N=512: ρ=0.47 (p=5.9e-07, n=104). H1 predicts ρ > 0.8. [F5_H1_crc_vs_degree.png](figures/F5_H1_crc_vs_degree.png)
- **F6 · H2: best coarsening factor over the density × skew grid.** 30 of 30 grid cells measured. At N = 512 the best CF is 1 in 28 cells, 2 in 2 cells. H2 predicts the best CF falls as skew rises. [F6_H2_best_cf_heatmap.png](figures/F6_H2_best_cf_heatmap.png)
- **F7 · H3: is the skew penalty specific to the GPU?** At N = 512, the GPU's advantage over cuSPARSE vs skew: Spearman ρ = -0.51 (n = 104). Lowest: as-735 (CoV 6.7) at 0.61×; swizzle is the best choice on 27 of 104 matrices. [F7_H3_skew.png](figures/F7_H3_skew.png)
- **F8 · H4: does the CPU close the gap at small N?** Geomean GPU speedup over the best CPU variant: N=16: 1.5×, N=32: 2.6×, N=64: 3.9×, N=128: 5.0×, N=256: 5.4×, N=512: 5.7×. Spearman ρ(N, speedup) = 0.54; H4 predicts the ratio grows with N. [F8_H4_gpu_vs_cpu_by_N.png](figures/F8_H4_gpu_vs_cpu_by_N.png)
## Tuning and ablations

- **F11 · How much does per-matrix tuning buy over the paper's fixed settings?** Tuning gains 1.51× [1.47, 1.55] over the paper's fixed CF 2 / RPB 8 across all (matrix, N); max 12.46×. [F11_tuning_gain_ecdf.png](figures/F11_tuning_gain_ecdf.png)
- **F13 · Learned configuration selector: how close to the best configuration?** Held-out (27 matrices, 160 samples), geomean t_best ÷ t_chosen: selector 0.935, 5-NN baseline 0.922, traffic-model rule 0.773, paper default 0.831, best fixed 0.777, perfect choice within the 5-config portfolio 0.980. Leave-one-matrix-out: 0.943. Deployed model: 3-NN over a portfolio of up to 6 configs, chosen by leave-one-matrix-out CV on the training matrices only (best kNN 0.935, best tree 0.917).  Measured in the kernel launcher (X10, 160 runs): 0.946 of the X2 oracle (held-out: the deployed model never saw these matrices). Choosing costs 0.070 ms on the host (features + model, median; 0.33× one SpMM call), paid once per graph. [F13_selector.png](figures/F13_selector.png)
- **F12 · Ablations at N = 512: vector width, read-only path, row swizzle, long-row split, 64-wide tile.** Geomean at N = 512: vector loads 1.034×, read-only path 0.999×, row swizzle 0.919× (swizzle only re-runs each matrix's 3 fastest configs). Long-row split, on the 50 matrices where it ran: geomean 0.99×, best 1.26× (Oregon-2). 64-wide tile on 104 matrices: geomean 0.97×, faster on 35 (best 1.02×). [F12_ablations.png](figures/F12_ablations.png)
- **T8 · What each optional knob is worth to the autotuner (best without ÷ best with).** As options the autotuner keeps only where they win, the knobs are worth (best without ÷ best with): row swizzle 1.089× at N = 16 (helps 36 matrices, max 1.73×), 1.009× at N = 512; long-row split 1.077× at N = 16 (helps 20 matrices, max 5.24×), 1.012× at N = 512; 64-wide tile 1.000× at N = 16 (helps 2 matrices, max 1.02×), 1.002× at N = 512; sub-warp rows 1.341× at N = 16 (helps 72 matrices, max 2.71×). F12's always-on ratios understate swizzle and split: they cost where they don't help and pay mostly at small N. [T8_option_value.csv](tables/T8_option_value.csv)
## Scaling

- **F9 · CPU strong scaling (course-required scaling plot).** N = 16, 32, 64, 128, 256, 512, omp dynamic 64. Speedup at 16 threads (Amdahl serial fraction s): amazon0312 9.4× (s=0.049); com-Amazon 7.6× (s=0.080); email-Enron 11.0× (s=0.031); grid_d128_cov0 11.5× (s=0.026); grid_d32_cov2 9.8× (s=0.044); grid_d64_cov1 10.5× (s=0.035); paper_er_m14_d10 10.8× (s=0.032); rmat_m18_d4 9.6× (s=0.045); web-BerkStan 11.0× (s=0.032); web-NotreDame 9.0× (s=0.052); wiki-RfA 10.8× (s=0.033); wiki-talk-temporal 6.5× (s=0.098). [F9_cpu_strong_scaling.png](figures/F9_cpu_strong_scaling.png)
- **F10 · Problem-size scaling (d = 16, CoV = 1).** At N = 512, tuned GFLOPS from M = 16384 to 1048576: 920 → 778 → 479 → 219. [F10_size_scaling.png](figures/F10_size_scaling.png)
- **F28 · GPU strong scaling: the same kernel on 8 to 36 SMs (green contexts).** From 8 to 36 SMs our best kernel speeds up 2.91× (geomean over 11 (matrix, N); linear would be 4.5×, 65% parallel efficiency), reaching 90% of its full-GPU speed at 32 SMs; cuSPARSE speeds up only 1.74× and flattens early. Ours vs cuSPARSE goes from 0.93× at 8 SMs to 1.62× at 36: cuSPARSE reaches its limit with few SMs, our kernel needs many resident warps to hide memory latency, so it gains from every SM. The GPU counterpart of the CPU thread-scaling plot (F9). [F28_sm_scaling.png](figures/F28_sm_scaling.png)
## Timing modes, energy, resources

- **F18 · L2 cliff: how much of the warm-cache speed survives a cold L2?** When B fits in L2 a cold start costs 1.26× (geomean, 2803 calls); when B is > 4× L2 1.00× (1894 calls). Ours-best vs best cuSPARSE: 1.30× warm, 1.29× cold. [F18_l2_cliff.png](figures/F18_l2_cliff.png)
- **F19 · Launch overhead: stream launches vs a CUDA graph.** Back-to-back stream launches cost 0.15 µs more per call than graph replay (median over 6532 calls); for kernels under 20 µs that is 1.5% of the time (684 calls). [F19_launch_overhead.png](figures/F19_launch_overhead.png)
- **F20 · Energy efficiency (GFLOP per joule) by implementation.** ours-best vs best cuSPARSE: 1.35× the work per joule (634 (matrix, N)); board power 136 W median (max 190), SM clock 2722 MHz median (min 1451; calls ≥ 50 µs, shorter ones are too brief for NVML's clock sample); 3906 GPU rows saw a power/thermal slowdown reason. [F20_energy.png](figures/F20_energy.png)
- **T6 · Registers, occupancy and waves per kernel configuration.** 64 configurations: registers 24–76 per thread, theoretical occupancy 0.50–1.00. The per-(matrix, N) winners run at 1.00 median theoretical occupancy (31% of them below 0.75). [T6_resources.csv](tables/T6_resources.csv)
## Tuning and ablations

- **F22 · Preprocessing break-even: after how many calls does setup work pay off?** row swizzle (vs ours, unsorted): never faster in 70% of 564 cases, repaid within a 800-call GCN run in 29% (median 13 calls when it pays); long-row split (vs ours, unsplit): never faster in 46% of 310 cases, repaid within a 800-call GCN run in 51% (median 62 calls when it pays); cuSPARSE ALG3 (vs other cuSPARSE): never faster in 43% of 634 cases, repaid within a 800-call GCN run in 56% (median 17 calls when it pays); cuSPARSE ALG3 (vs ours, tuned): never faster in 86% of 634 cases, repaid within a 800-call GCN run in 13% (median 30 calls when it pays). [F22_breakeven.png](figures/F22_breakeven.png)
- **F26 · Small N: packing 2–4 rows into a warp (sub-warp mapping).** N = 16: best-of-both vs full-warp only 1.34× geomean (sub-warp wins on 69% of 106 matrices, max 2.71×); vs best cuSPARSE 0.89× → 1.19×; N = 32: best-of-both vs full-warp only 1.08× geomean (sub-warp wins on 46% of 106 matrices, max 1.49×); vs best cuSPARSE 1.04× → 1.12×. Short rows leave most of a 32-lane warp idle at small N; 16 or 8 lanes per row fill it. [F26_subwarp.png](figures/F26_subwarp.png)
## Cross-generation

- **F21 · Across five GPU generations: do the paper's claims hold? (N = 512).** Geomean speedup over the best cuSPARSE algorithm on the 18 matrices every GPU ran — P4000: authors' CF 2 1.18×, tuned 1.29×; 2080 SUPER: authors' CF 2 1.10×, tuned 1.24×; A4000: authors' CF 2 1.09×, tuned 1.21×; 4060 Ti: authors' CF 2 1.26×, tuned 1.60×; 5060 Ti: authors' CF 2 0.95×, tuned 1.49×. The paper reported 1.37–1.43× for its CF 2 kernel on Pascal/Turing (against the older csrmm2). [F21_cross_generation.png](figures/F21_cross_generation.png) [T7_cross_generation.csv](tables/T7_cross_generation.csv)
## Locality

- **F25 · H5: does vertex order matter on a big-L2 GPU?** 15 graphs, geomean speedup over the original numbering at N = 512 — random: ours 0.88×, cuSPARSE 0.90×; degree: ours 0.94×, cuSPARSE 0.98×; rcm: ours 1.00×, cuSPARSE 1.01×. Speedup vs change in 32-row B reuse: Spearman ρ = 0.53 (n = 45). [F25_locality.png](figures/F25_locality.png)
## Precision

- **F27 · Half-precision features: fp16 B and C, fp32 accumulation.** At N = 512 over 20 matrices: fp16 makes our kernel 1.78× faster (cuSPARSE 2.04×), and in fp16 ours vs best cuSPARSE is 1.27×. Half of B's bytes is the whole gain on a bandwidth-bound kernel. Every fp16 row (4290) passed validation against the fp16-rounded B with tolerance 1.5e-3·Σ|a·b| on top of the fp32 bound (fp16 rounding of C and, for cuSPARSE, of A). (The per-row max relative error is not a useful fp16 accuracy measure: outputs near zero underflow.) [F27_fp16.png](figures/F27_fp16.png)
## CPU variants

- **T3 · CPU variants at N = 512, 16 threads.** 16-thread speedup over serial: geomean 9.8×. MKL vs best OpenMP: 1.32×. Blocking vs row-parallel: 0.73×. AVX2 and scalar vs AVX-512: 0.95× / 0.90×. [T3_cpu_variants.csv](tables/T3_cpu_variants.csv)
## End to end (PyTorch)

- **T5 · End to end: 2-layer GCN training epoch and aggregation time (PyTorch op).** Training epoch vs torch.sparse (cuSPARSE, incl. its backward): geomean 2.33× faster (max 7.84× on grid_d16_cov1, hidden 16); aggregation alone 1.71×; selector vs paper config on aggregation 1.17× (max 2.11×). Features and labels are random with the real datasets' dimensions. [T5_gcn.csv](tables/T5_gcn.csv)
- **F29 · Max aggregation (GraphSAGE max-pool): our kernel vs PyTorch gather + scatter_reduce(amax).** Max aggregation vs PyTorch's gather + scatter_reduce(amax): geomean 6.91× faster over 17 (graph, N), max 17.20× (pubmed, N = 256). PyTorch materialises one message per edge (nnz × N floats); our kernel keeps the running max in registers, so its extra memory is only the output (geomean 10× less); the baseline ran out of memory on 1 (graph, N). cuSPARSE has no max-SpMM, so this is the baseline a GNN library would use. A training step (forward + backward to X) is 7.81× faster (geomean over 15): our backward re-finds each maximum's edge instead of storing per-edge messages. [F29_maxagg.png](figures/F29_maxagg.png)
## Profiling

- **F23 · An analytical traffic model: load sectors exactly, DRAM from the B column slice.** Predicted global-load sectors match Nsight Compute on 608 profiled calls of our and the authors' kernels (median error 0.00%, max 3.50%), from the matrix structure alone. It is exact on every other call; the errors are the authors' naive kernel at N = 16 (18 calls, max 3.50%), which packs two rows into one warp, so the model is a lower bound there. DRAM reads are 1.50× the compulsory minimum when the B column slice fits in L2 (328 calls) and 3.87× when it does not (280): the column blocking is an implicit L2 tiling of B, and coarsening (larger CF) widens the slice. [F23_traffic_model.png](figures/F23_traffic_model.png)
- **F24 · Warp timelines: where the load imbalance is, and what row swizzle does to it.** 20 traced kernels. In the most imbalanced one of at least 100 µs (wiki-Talk, 14.82 ms), 85% of the kernel is a tail after half the SMs have finished; row swizzle leaves 83% and runs 0.97× as fast. Its longest row (100022 nonzeros) is one warp's work and alone takes 100% of the swizzled kernel: no row order fixes that, only splitting long rows. Median tail: 10% unsorted, 1% swizzled. [F24_warp_timelines.png](figures/F24_warp_timelines.png)
- **F14 · Roofline: where each kernel sits (Nsight Compute, base clocks).** 966 profiled calls; median arithmetic intensity 1.13 flop per DRAM byte (0.5 if every B read hit DRAM). Median DRAM bandwidth 217 GB/s, max 423 of 448. [F14_roofline.png](figures/F14_roofline.png)
- **F15 · Why warps wait: stall reasons per variant.** Dominant stall on amazon0601 at N = 512: long scoreboard (memory-latency bound, as expected for SpMM). [F15_stalls.png](figures/F15_stalls.png)
## Measurement quality

- **F17 · Measurement noise: trial-to-trial coefficient of variation.** 219 of 81045 measurements have CV > 5% (flagged for re-runs); GPU median CV 0.08%. [F17_noise.png](figures/F17_noise.png)
