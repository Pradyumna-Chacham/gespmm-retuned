# H1: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 706 warm cells, commit ac54bb447c4d, nodes c10, c4, c5, c50, c51, c58, c7, c8, c9. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 706 | 1.358 | 597/21/88 | 1.088 | 1.196 | 0.973 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 160 | 1.183 | 122/3/35 | 0.968 | 1.086 | 0.878 | nan | nan |
| in-sample | 546 | 1.414 | 475/18/53 | 1.126 | 1.230 | 1.003 | nan | nan |

## G2 · oracle gap: FS search minimum vs H1 (warm, cross-run)

- cells in both: 705 of 706
- FS min ÷ H1 auto time: **0.918** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ H1 cuSPARSE-best: 0.998
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.086**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.100
  - in-sample: 546 cells, drift-corrected gap 1.082

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 706 | 1.365 | 621/23/62 | 0.988 | nan |
| graph | 706 | 1.354 | 593/24/89 | 0.970 | nan |
| warm | 706 | 1.358 | 597/21/88 | 0.973 | nan |

- auto vs cuSPARSE call changes from warm to cold on **7.1%** of (matrix, N) (50 of 706); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **1.3%** of (matrix, N) (9 of 706); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.103, cuSPARSE-best 1.108
- graph ÷ warm time: auto 0.999, cuSPARSE-best 0.996

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.400 | 1.391 | 1.394 |
| 32 | 1.173 | 1.159 | 1.160 |
| 64 | 1.276 | 1.275 | 1.278 |
| 128 | 1.418 | 1.407 | 1.415 |
| 256 | 1.474 | 1.469 | 1.475 |
| 512 | 1.479 | 1.455 | 1.458 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 530 of 12002 (4.4%); values [0.0, 4.0, 1024.0, 1028.0] (4 = SW power cap)
- SM clock (row averages): 1972–2895 MHz, median 2737

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 578 | 1.292 |
| False | True | 3 | 1.456 |
| True | False | 118 | 1.743 |
| True | True | 7 | 1.212 |

- all cells 1.3583; cells with neither row flagged 1.2922 (578 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.835 / 0.997 / 1.005; corr(log speed ratio, log clock ratio) = -0.47
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.3188

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.198 | 1.198 (18) |
| grid | 252 | 1.757 | 1.667 (171) |
| paper_er | 18 | 1.446 | 1.340 (14) |
| rmat | 18 | 1.150 | 1.209 (14) |
| size | 18 | 1.105 | 0.958 (12) |
| snap | 382 | 1.170 | 1.159 (349) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.198 | 15/0/3 | 1.210 | 1.231 | 1.112 | nan | nan |
| grid | 252 | 1.757 | 249/1/2 | 1.315 | 1.495 | 1.187 | nan | nan |
| paper_er | 18 | 1.446 | 15/0/3 | 1.489 | 1.207 | 1.312 | nan | nan |
| rmat | 18 | 1.150 | 8/0/10 | 0.840 | 1.213 | 0.880 | nan | nan |
| size | 18 | 1.105 | 12/0/6 | 1.092 | 0.998 | 1.070 | nan | nan |
| snap | 382 | 1.170 | 298/20/64 | 0.953 | 1.038 | 0.836 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 400 | 1.171 | 313/20/67 | 0.963 | 1.046 | 0.847 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 385, cusparse_csr_alg2 185, cusparse_default 124, cusparse_csr_alg1 12
