# HS: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 699 warm cells, commit inf, nodes c22. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 699 | 1.069 | 447/41/211 | 0.998 | 0.924 | 0.825 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 154 | 1.112 | 100/12/42 | 1.069 | 0.993 | 0.839 | nan | nan |
| in-sample | 545 | 1.058 | 347/29/169 | 0.979 | 0.905 | 0.821 | nan | nan |

## G2 · oracle gap: Z2S search minimum vs HS (warm, cross-run)

- cells in both: 695 of 699
- Z2S min ÷ HS auto time: **0.957** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, Z2S ÷ HS cuSPARSE-best: 1.005
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.050**
- search headline (cuSPARSE ÷ search min, both Z2S): 1.122

  - held-out: 153 cells, drift-corrected gap 1.083
  - in-sample: 542 cells, drift-corrected gap 1.040

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| warm | 699 | 1.069 | 447/41/211 | 0.825 | nan |
- cold ÷ warm time: auto nan, cuSPARSE-best nan
- graph ÷ warm time: auto nan, cuSPARSE-best nan

auto ÷ cuSPARSE by N:

| N | warm |
|---|---|
| 16 | 1.008 |
| 32 | 0.995 |
| 64 | 1.058 |
| 128 | 1.110 |
| 256 | 1.125 |
| 512 | 1.135 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 2968 of 8388 (35.4%); values [0.0, 4.0, 32.0, 36.0] (4 = SW power cap)
- SM clock (row averages): 1650–1965 MHz, median 1865

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 382 | 1.059 |
| False | True | 30 | 1.128 |
| True | False | 39 | 1.128 |
| True | True | 248 | 1.069 |

- all cells 1.0695; cells with neither row flagged 1.0593 (382 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.990 / 1.000 / 1.010; corr(log speed ratio, log clock ratio) = 0.01
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 1.0694

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.366 | 1.366 (18) |
| grid | 252 | 1.009 | 0.941 (82) |
| paper_er | 18 | 1.288 | 1.251 (17) |
| rmat | 18 | 0.907 | 0.925 (5) |
| size | 18 | 1.202 | 1.125 (14) |
| snap | 375 | 1.092 | 1.069 (246) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.366 | 15/2/1 | 1.380 | 1.311 | 1.096 | nan | nan |
| grid | 252 | 1.009 | 147/11/94 | 0.935 | 0.870 | 0.808 | nan | nan |
| paper_er | 18 | 1.288 | 16/0/2 | 1.271 | 0.958 | 1.169 | nan | nan |
| rmat | 18 | 0.907 | 3/0/15 | 1.099 | 0.947 | 0.843 | nan | nan |
| size | 18 | 1.202 | 15/0/3 | 1.218 | 0.979 | 1.101 | nan | nan |
| snap | 375 | 1.092 | 251/28/96 | 1.001 | 0.941 | 0.799 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 393 | 1.103 | 266/30/97 | 1.015 | 0.956 | 0.810 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 431, cusparse_csr_alg2 134, cusparse_default 130, cusparse_csr_alg1 4
