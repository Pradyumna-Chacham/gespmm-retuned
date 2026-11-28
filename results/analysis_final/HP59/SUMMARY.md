# HP59: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 708 warm cells, commit ac54bb447c4d, nodes c59. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 708 | 0.989 | 301/105/302 | 0.644 | 0.968 | 0.627 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 162 | 1.011 | 86/19/57 | 0.702 | 0.995 | 0.662 | nan | nan |
| in-sample | 546 | 0.982 | 215/86/245 | 0.628 | 0.960 | 0.618 | nan | nan |

## G2 · oracle gap: FS search minimum vs HP59 (warm, cross-run)

- cells in both: 705 of 708
- FS min ÷ HP59 auto time: **2.585** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ HP59 cuSPARSE-best: 3.862
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.494**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.291
  - in-sample: 546 cells, drift-corrected gap 1.558

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 708 | 1.015 | 352/57/299 | 0.644 | nan |
| graph | 708 | 0.989 | 318/33/357 | 0.629 | nan |
| warm | 708 | 0.989 | 301/105/302 | 0.627 | nan |

- auto vs cuSPARSE call changes from warm to cold on **22.6%** of (matrix, N) (160 of 708); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **15.7%** of (matrix, N) (111 of 708); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.126, cuSPARSE-best 1.156
- graph ÷ warm time: auto 1.003, cuSPARSE-best 1.003

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.123 | 1.036 | 1.033 |
| 32 | 1.023 | 0.972 | 0.975 |
| 64 | 0.969 | 0.970 | 0.965 |
| 128 | 0.976 | 0.964 | 0.971 |
| 256 | 1.017 | 1.004 | 1.001 |
| 512 | 0.989 | 0.986 | 0.990 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 6148 of 12031 (51.1%); values [4.0, 1024.0, 1028.0] (4 = SW power cap)
- SM clock (row averages): 1177–2355 MHz, median 2242

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 178 | 0.973 |
| False | True | 35 | 0.998 |
| True | False | 101 | 0.941 |
| True | True | 394 | 1.008 |

- all cells 0.9888; cells with neither row flagged 0.9730 (178 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.685 / 0.971 / 1.054; corr(log speed ratio, log clock ratio) = 0.05
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 0.9020

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.066 | 1.061 (14) |
| grid | 252 | 0.982 | 0.969 (7) |
| paper_er | 18 | 0.957 | 0.365 (1) |
| rmat | 18 | 0.941 | nan (0) |
| size | 18 | 0.999 | 1.162 (3) |
| snap | 384 | 0.993 | 0.968 (153) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.066 | 14/1/3 | 1.081 | 1.192 | 1.135 | nan | nan |
| grid | 252 | 0.982 | 84/62/106 | 0.549 | 0.993 | 0.550 | nan | nan |
| paper_er | 18 | 0.957 | 11/2/5 | 1.066 | 0.879 | 1.097 | nan | nan |
| rmat | 18 | 0.941 | 4/2/12 | 0.431 | 0.997 | 0.379 | nan | nan |
| size | 18 | 0.999 | 9/1/8 | 0.930 | 0.914 | 0.937 | nan | nan |
| snap | 384 | 0.993 | 179/37/168 | 0.684 | 0.948 | 0.651 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 402 | 0.996 | 193/38/171 | 0.698 | 0.957 | 0.668 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 407, cusparse_default 205, cusparse_csr_alg2 81, cusparse_csr_alg1 15
