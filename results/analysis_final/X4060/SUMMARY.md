# X4060: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 706 warm cells, commit ac54bb447c4d, nodes c0, c1, c2, c23, c24, c3, c37, c43, c44, c60. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 706 | 1.397 | 594/19/93 | 1.220 | 1.277 | 1.063 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 160 | 1.202 | 125/6/29 | 1.085 | 1.138 | 0.932 | nan | nan |
| in-sample | 546 | 1.460 | 469/13/64 | 1.262 | 1.321 | 1.104 | nan | nan |

## G2 · oracle gap: FS search minimum vs X4060 (warm, cross-run)

- cells in both: 705 of 706
- FS min ÷ X4060 auto time: **0.727** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ X4060 cuSPARSE-best: 0.768
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.056**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.083
  - in-sample: 546 cells, drift-corrected gap 1.049

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| warm | 706 | 1.397 | 594/19/93 | 1.063 | nan |
- cold ÷ warm time: auto nan, cuSPARSE-best nan
- graph ÷ warm time: auto nan, cuSPARSE-best nan

auto ÷ cuSPARSE by N:

| N | warm |
|---|---|
| 16 | 1.337 |
| 32 | 1.147 |
| 64 | 1.336 |
| 128 | 1.510 |
| 256 | 1.547 |
| 512 | 1.557 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 1174 of 8472 (13.9%); values [0.0, 4.0, 1024.0, 1028.0] (4 = SW power cap)
- SM clock (row averages): 2310–2820 MHz, median 2760

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 495 | 1.271 |
| False | True | 16 | 1.585 |
| True | False | 140 | 1.879 |
| True | True | 55 | 1.480 |

- all cells 1.3969; cells with neither row flagged 1.2712 (495 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.930 / 1.000 / 1.000; corr(log speed ratio, log clock ratio) = -0.27
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.3842

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.344 | 1.344 (18) |
| grid | 252 | 1.908 | 1.700 (122) |
| paper_er | 18 | 1.390 | 1.352 (12) |
| rmat | 18 | 1.144 | 1.265 (7) |
| size | 18 | 1.021 | 0.972 (14) |
| snap | 382 | 1.167 | 1.146 (322) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.344 | 17/1/0 | 1.337 | 1.288 | 1.131 | nan | nan |
| grid | 252 | 1.908 | 249/2/1 | 1.550 | 1.622 | 1.356 | nan | nan |
| paper_er | 18 | 1.390 | 14/0/4 | 1.449 | 1.307 | 1.343 | nan | nan |
| rmat | 18 | 1.144 | 10/1/7 | 1.089 | 1.240 | 0.958 | nan | nan |
| size | 18 | 1.021 | 11/0/7 | 1.057 | 1.029 | 1.042 | nan | nan |
| snap | 382 | 1.167 | 293/15/74 | 1.040 | 1.101 | 0.897 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 400 | 1.175 | 310/16/74 | 1.052 | 1.109 | 0.906 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 426, cusparse_default 148, cusparse_csr_alg2 132
