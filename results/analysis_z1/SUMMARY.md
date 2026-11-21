# Z1: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 705 warm cells, commit 9f0336d1b3b4, nodes c10, c4, c5, c7, c8, c9. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 705 | 1.255 | 539/19/147 | 1.093 | 1.199 | 0.976 | 1.481 | 1.456 |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 159 | 1.120 | 110/1/48 | 0.972 | 1.087 | 0.878 | 1.311 | 1.281 |
| in-sample | 546 | 1.297 | 429/18/99 | 1.131 | 1.234 | 1.007 | 1.535 | 1.512 |

## G2 · confirmation of the Y2 search winners (warm)

- cells with the Y2 argmin config present in Z1: 705 of 705
- Z1 ÷ Y2 time of the same winning config: **1.011** (winner's curse + node / day drift)
- Z1 ÷ Y2 time of cuSPARSE-best (drift control, no selection): 1.003
- selection-only shrinkage (config ratio ÷ control): **1.008**
- tuned ÷ cuSPARSE headline: Y2 search 1.467 → confirmed in one run 1.456

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 705 | 1.263 | 563/21/121 | 0.991 | 1.445 |
| graph | 705 | 1.253 | 541/16/148 | 0.973 | 1.450 |
| warm | 705 | 1.255 | 539/19/147 | 0.976 | 1.456 |

- auto vs cuSPARSE call changes from warm to cold on **8.9%** of (matrix, N) (63 of 705); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **1.3%** of (matrix, N) (9 of 705); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.103, cuSPARSE-best 1.109
- graph ÷ warm time: auto 0.998, cuSPARSE-best 0.996

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.358 | 1.340 | 1.343 |
| 32 | 1.122 | 1.113 | 1.114 |
| 64 | 1.154 | 1.168 | 1.167 |
| 128 | 1.259 | 1.244 | 1.249 |
| 256 | 1.304 | 1.285 | 1.289 |
| 512 | 1.408 | 1.393 | 1.395 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 1273 of 20365 (6.3%); values [0.0, 4.0] (4 = SW power cap)
- SM clock (row averages): 1035–2827 MHz, median 2737

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 600 | 1.199 |
| False | True | 7 | 1.341 |
| True | False | 96 | 1.657 |
| True | True | 2 | 1.352 |

- all cells 1.2551; cells with neither row flagged 1.1993 (600 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.860 / 0.997 / 1.003; corr(log speed ratio, log clock ratio) = -0.58
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.2200

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.189 | 1.189 (18) |
| grid | 252 | 1.518 | 1.408 (188) |
| paper_er | 18 | 1.479 | 1.468 (15) |
| rmat | 18 | 1.191 | 1.232 (13) |
| size | 18 | 1.083 | 1.050 (16) |
| snap | 381 | 1.112 | 1.097 (350) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.189 | 14/0/4 | 1.189 | 1.232 | 1.117 | 1.431 | 1.425 |
| grid | 252 | 1.518 | 229/5/18 | 1.314 | 1.500 | 1.192 | 1.881 | 1.854 |
| paper_er | 18 | 1.479 | 17/0/1 | 1.503 | 1.202 | 1.307 | 1.561 | 1.564 |
| rmat | 18 | 1.191 | 11/1/6 | 0.847 | 1.210 | 0.876 | 1.425 | 1.403 |
| size | 18 | 1.083 | 12/1/5 | 1.088 | 1.021 | 1.084 | 1.252 | 1.229 |
| snap | 381 | 1.112 | 256/12/113 | 0.960 | 1.040 | 0.839 | 1.276 | 1.251 |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 399 | 1.115 | 270/12/117 | 0.970 | 1.048 | 0.850 | 1.283 | 1.258 |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 376, cusparse_csr_alg2 174, cusparse_default 142, cusparse_csr_alg1 13
