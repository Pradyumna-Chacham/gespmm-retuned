# H2: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 706 warm cells, commit ac54bb447c4d, nodes c10, c4, c5, c50, c51, c52, c53, c58, c7, c8, c9. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 706 | 1.360 | 593/27/86 | 1.088 | 1.199 | 0.974 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 160 | 1.182 | 120/6/34 | 0.971 | 1.088 | 0.880 | nan | nan |
| in-sample | 546 | 1.417 | 473/21/52 | 1.126 | 1.234 | 1.004 | nan | nan |

## G2 · oracle gap: FS search minimum vs H2 (warm, cross-run)

- cells in both: 705 of 706
- FS min ÷ H2 auto time: **0.921** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ H2 cuSPARSE-best: 0.999
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.085**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.101
  - in-sample: 546 cells, drift-corrected gap 1.081

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 706 | 1.366 | 622/18/66 | 0.990 | nan |
| graph | 706 | 1.356 | 591/25/90 | 0.972 | nan |
| warm | 706 | 1.360 | 593/27/86 | 0.974 | nan |

- auto vs cuSPARSE call changes from warm to cold on **6.9%** of (matrix, N) (49 of 706); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **1.4%** of (matrix, N) (10 of 706); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.105, cuSPARSE-best 1.110
- graph ÷ warm time: auto 0.999, cuSPARSE-best 0.996

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.402 | 1.392 | 1.394 |
| 32 | 1.169 | 1.157 | 1.161 |
| 64 | 1.279 | 1.278 | 1.279 |
| 128 | 1.420 | 1.411 | 1.417 |
| 256 | 1.475 | 1.471 | 1.476 |
| 512 | 1.481 | 1.458 | 1.462 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 476 of 12002 (4.0%); values [0.0, 4.0, 1024.0, 1028.0] (4 = SW power cap)
- SM clock (row averages): 210–2902 MHz, median 2737

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 588 | 1.297 |
| False | True | 6 | 1.491 |
| True | False | 106 | 1.766 |
| True | True | 6 | 1.212 |

- all cells 1.3597; cells with neither row flagged 1.2975 (588 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.856 / 0.997 / 1.005; corr(log speed ratio, log clock ratio) = -0.23
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.3293

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.199 | 1.199 (18) |
| grid | 252 | 1.763 | 1.688 (165) |
| paper_er | 18 | 1.451 | 1.444 (16) |
| rmat | 18 | 1.148 | 1.196 (15) |
| size | 18 | 1.117 | 1.040 (16) |
| snap | 382 | 1.169 | 1.164 (358) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.199 | 15/0/3 | 1.211 | 1.230 | 1.114 | nan | nan |
| grid | 252 | 1.763 | 250/0/2 | 1.315 | 1.503 | 1.190 | nan | nan |
| paper_er | 18 | 1.451 | 15/0/3 | 1.486 | 1.219 | 1.315 | nan | nan |
| rmat | 18 | 1.148 | 7/1/10 | 0.844 | 1.210 | 0.879 | nan | nan |
| size | 18 | 1.117 | 12/0/6 | 1.099 | 1.017 | 1.081 | nan | nan |
| snap | 382 | 1.169 | 294/26/62 | 0.953 | 1.038 | 0.837 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 400 | 1.170 | 309/26/65 | 0.963 | 1.046 | 0.848 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 384, cusparse_csr_alg2 160, cusparse_default 150, cusparse_csr_alg1 12
