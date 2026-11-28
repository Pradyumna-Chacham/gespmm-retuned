# X2080: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 698 warm cells, commit ac54bb447c4d, nodes c22. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 698 | 0.886 | 237/26/435 | 0.870 | 0.932 | 0.825 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 154 | 1.019 | 79/11/64 | 1.023 | 1.006 | 0.839 | nan | nan |
| in-sample | 544 | 0.851 | 158/15/371 | 0.831 | 0.911 | 0.821 | nan | nan |

## G2 · oracle gap: FS search minimum vs X2080 (warm, cross-run)

- cells in both: 698 of 698
- FS min ÷ X2080 auto time: **0.369** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ X2080 cuSPARSE-best: 0.617
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.670**
- search headline (cuSPARSE ÷ search min, both FS): 1.479

  - held-out: 154 cells, drift-corrected gap 1.282
  - in-sample: 544 cells, drift-corrected gap 1.800

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| warm | 698 | 0.886 | 237/26/435 | 0.825 | nan |
- cold ÷ warm time: auto nan, cuSPARSE-best nan
- graph ÷ warm time: auto nan, cuSPARSE-best nan

auto ÷ cuSPARSE by N:

| N | warm |
|---|---|
| 16 | 0.966 |
| 32 | 0.929 |
| 64 | 0.841 |
| 128 | 0.862 |
| 256 | 0.855 |
| 512 | 0.866 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 3367 of 8376 (40.2%); values [0.0, 4.0, 32.0, 36.0] (4 = SW power cap)
- SM clock (row averages): 1650–1965 MHz, median 1875

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 351 | 0.926 |
| False | True | 24 | 0.846 |
| True | False | 27 | 1.025 |
| True | True | 296 | 0.831 |

- all cells 0.8855; cells with neither row flagged 0.9265 (351 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.987 / 1.000 / 1.010; corr(log speed ratio, log clock ratio) = -0.12
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 0.8853

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.316 | 1.329 (16) |
| grid | 252 | 0.750 | 0.724 (66) |
| paper_er | 18 | 1.038 | 1.019 (11) |
| rmat | 18 | 0.807 | nan (0) |
| size | 18 | 0.967 | 0.910 (12) |
| snap | 374 | 0.964 | 0.964 (246) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.316 | 15/1/2 | 1.364 | 1.309 | 1.098 | nan | nan |
| grid | 252 | 0.750 | 26/5/221 | 0.726 | 0.880 | 0.809 | nan | nan |
| paper_er | 18 | 1.038 | 9/1/8 | 1.119 | 0.959 | 1.173 | nan | nan |
| rmat | 18 | 0.807 | 2/2/14 | 1.043 | 0.935 | 0.843 | nan | nan |
| size | 18 | 0.967 | 12/0/6 | 1.090 | 0.978 | 1.100 | nan | nan |
| snap | 374 | 0.964 | 173/17/184 | 0.932 | 0.949 | 0.799 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 392 | 0.978 | 188/18/186 | 0.948 | 0.963 | 0.810 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 431, cusparse_csr_alg2 146, cusparse_default 116, cusparse_csr_alg1 5
