# XA4: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 706 warm cells, commit ac54bb447c4d, nodes c16, c17, c19, c35, c36. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 706 | 1.044 | 400/85/221 | 0.921 | 1.031 | 0.842 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 160 | 1.092 | 106/11/43 | 0.988 | 1.061 | 0.873 | nan | nan |
| in-sample | 546 | 1.031 | 294/74/178 | 0.902 | 1.023 | 0.833 | nan | nan |

## G2 · oracle gap: FS search minimum vs XA4 (warm, cross-run)

- cells in both: 705 of 706
- FS min ÷ XA4 auto time: **0.453** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ XA4 cuSPARSE-best: 0.640
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.414**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.192
  - in-sample: 546 cells, drift-corrected gap 1.486

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| warm | 706 | 1.044 | 400/85/221 | 0.842 | nan |
- cold ÷ warm time: auto nan, cuSPARSE-best nan
- graph ÷ warm time: auto nan, cuSPARSE-best nan

auto ÷ cuSPARSE by N:

| N | warm |
|---|---|
| 16 | 1.083 |
| 32 | 1.006 |
| 64 | 1.011 |
| 128 | 1.040 |
| 256 | 1.060 |
| 512 | 1.067 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 6926 of 8472 (81.8%); values [0.0, 4.0, 32.0, 36.0, 72.0, 76.0] (4 = SW power cap)
- SM clock (row averages): 817–1950 MHz, median 1590

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 71 | 1.068 |
| False | True | 10 | 1.181 |
| True | False | 39 | 1.051 |
| True | True | 586 | 1.039 |

- all cells 1.0441; cells with neither row flagged 1.0684 (71 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.766 / 0.979 / 1.169; corr(log speed ratio, log clock ratio) = -0.04
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 0.9959

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.173 | 1.488 (6) |
| grid | 252 | 1.009 | nan (0) |
| paper_er | 18 | 1.093 | 0.652 (1) |
| rmat | 18 | 1.078 | nan (0) |
| size | 18 | 1.002 | 0.803 (1) |
| snap | 382 | 1.060 | 1.048 (63) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.173 | 15/0/3 | 1.199 | 1.218 | 1.138 | nan | nan |
| grid | 252 | 1.009 | 131/33/88 | 0.869 | 1.011 | 0.777 | nan | nan |
| paper_er | 18 | 1.093 | 14/0/4 | 1.157 | 1.083 | 1.203 | nan | nan |
| rmat | 18 | 1.078 | 10/4/4 | 1.031 | 1.081 | 0.829 | nan | nan |
| size | 18 | 1.002 | 11/1/6 | 1.024 | 1.061 | 1.146 | nan | nan |
| snap | 382 | 1.060 | 219/47/116 | 0.925 | 1.030 | 0.848 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 400 | 1.065 | 234/47/119 | 0.936 | 1.038 | 0.860 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 512, cusparse_default 105, cusparse_csr_alg2 88, cusparse_csr_alg1 1
