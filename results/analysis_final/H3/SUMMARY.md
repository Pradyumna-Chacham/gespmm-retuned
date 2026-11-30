# H3: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 706 warm cells, commit ac54bb447c4d, nodes c10, c4, c5, c50, c51, c52, c53, c58, c9. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 706 | 1.359 | 596/22/88 | 1.089 | 1.199 | 0.974 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 160 | 1.183 | 120/4/36 | 0.968 | 1.088 | 0.879 | nan | nan |
| in-sample | 546 | 1.416 | 476/18/52 | 1.127 | 1.233 | 1.004 | nan | nan |

## G2 · oracle gap: FS search minimum vs H3 (warm, cross-run)

- cells in both: 705 of 706
- FS min ÷ H3 auto time: **0.919** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ H3 cuSPARSE-best: 0.997
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.085**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.100
  - in-sample: 546 cells, drift-corrected gap 1.081

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 706 | 1.367 | 624/20/62 | 0.989 | nan |
| graph | 706 | 1.356 | 592/25/89 | 0.971 | nan |
| warm | 706 | 1.359 | 596/22/88 | 0.974 | nan |

- auto vs cuSPARSE call changes from warm to cold on **6.9%** of (matrix, N) (49 of 706); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **1.3%** of (matrix, N) (9 of 706); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.103, cuSPARSE-best 1.109
- graph ÷ warm time: auto 0.999, cuSPARSE-best 0.996

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.400 | 1.389 | 1.391 |
| 32 | 1.175 | 1.160 | 1.164 |
| 64 | 1.276 | 1.276 | 1.275 |
| 128 | 1.420 | 1.408 | 1.417 |
| 256 | 1.476 | 1.470 | 1.476 |
| 512 | 1.484 | 1.461 | 1.465 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 477 of 12002 (4.0%); values [0.0, 4.0, 1024.0, 1028.0] (4 = SW power cap)
- SM clock (row averages): 2055–2895 MHz, median 2737

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 602 | 1.306 |
| False | True | 4 | 1.275 |
| True | False | 92 | 1.772 |
| True | True | 8 | 1.337 |

- all cells 1.3595; cells with neither row flagged 1.3063 (602 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.860 / 0.997 / 1.005; corr(log speed ratio, log clock ratio) = -0.47
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.3231

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.200 | 1.200 (18) |
| grid | 252 | 1.760 | 1.694 (180) |
| paper_er | 18 | 1.445 | 1.373 (16) |
| rmat | 18 | 1.146 | 1.125 (16) |
| size | 18 | 1.115 | 1.094 (16) |
| snap | 382 | 1.170 | 1.165 (356) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.200 | 15/0/3 | 1.214 | 1.234 | 1.115 | nan | nan |
| grid | 252 | 1.760 | 249/1/2 | 1.317 | 1.502 | 1.188 | nan | nan |
| paper_er | 18 | 1.445 | 15/0/3 | 1.492 | 1.210 | 1.314 | nan | nan |
| rmat | 18 | 1.146 | 7/1/10 | 0.840 | 1.210 | 0.881 | nan | nan |
| size | 18 | 1.115 | 12/0/6 | 1.097 | 1.016 | 1.079 | nan | nan |
| snap | 382 | 1.170 | 298/20/64 | 0.953 | 1.038 | 0.837 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 400 | 1.171 | 313/20/67 | 0.963 | 1.046 | 0.848 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 384, cusparse_csr_alg2 171, cusparse_default 137, cusparse_csr_alg1 14
