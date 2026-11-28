# XP4: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 700 warm cells, commit ac54bb447c4d, nodes c14, c15. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 700 | 1.094 | 498/51/151 | 0.875 | 1.058 | 0.950 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 155 | 1.119 | 125/6/24 | 0.948 | 1.029 | 0.974 | nan | nan |
| in-sample | 545 | 1.087 | 373/45/127 | 0.855 | 1.066 | 0.943 | nan | nan |

## G2 · oracle gap: FS search minimum vs XP4 (warm, cross-run)

- cells in both: 700 of 700
- FS min ÷ XP4 auto time: **0.200** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ XP4 cuSPARSE-best: 0.270
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.351**
- search headline (cuSPARSE ÷ search min, both FS): 1.478

  - held-out: 155 cells, drift-corrected gap 1.168
  - in-sample: 545 cells, drift-corrected gap 1.408

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| warm | 700 | 1.094 | 498/51/151 | 0.950 | nan |
- cold ÷ warm time: auto nan, cuSPARSE-best nan
- graph ÷ warm time: auto nan, cuSPARSE-best nan

auto ÷ cuSPARSE by N:

| N | warm |
|---|---|
| 16 | 1.183 |
| 32 | 1.076 |
| 64 | 1.077 |
| 128 | 1.085 |
| 256 | 1.070 |
| 512 | 1.075 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 2064 of 8400 (24.6%); values [0.0, 4.0] (4 = SW power cap)
- SM clock (row averages): 1202–1708 MHz, median 1708

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 307 | 1.076 |
| False | True | 11 | 1.108 |
| True | False | 312 | 1.100 |
| True | True | 70 | 1.145 |

- all cells 1.0941; cells with neither row flagged 1.0764 (307 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.937 / 0.988 / 1.000; corr(log speed ratio, log clock ratio) = -0.05
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.0727

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.099 | 1.082 (16) |
| grid | 252 | 1.036 | 1.041 (101) |
| paper_er | 18 | 1.160 | 1.149 (9) |
| rmat | 18 | 1.210 | 1.584 (1) |
| size | 18 | 1.038 | 1.034 (14) |
| snap | 376 | 1.129 | 1.095 (166) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.099 | 13/2/3 | 1.111 | 1.076 | 1.086 | nan | nan |
| grid | 252 | 1.036 | 138/32/82 | 0.742 | 1.074 | 0.932 | nan | nan |
| paper_er | 18 | 1.160 | 16/0/2 | 1.200 | 1.068 | 1.217 | nan | nan |
| rmat | 18 | 1.210 | 18/0/0 | 0.938 | 1.200 | 1.135 | nan | nan |
| size | 18 | 1.038 | 11/1/6 | 1.006 | 0.960 | 1.125 | nan | nan |
| snap | 376 | 1.129 | 302/16/58 | 0.942 | 1.044 | 0.929 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 394 | 1.127 | 315/18/61 | 0.949 | 1.046 | 0.935 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 344, cusparse_default 188, cusparse_csr_alg2 159, cusparse_csr_alg1 9
