# HP27: same-run headline, confirmation, cold / graph timing (GPU.md G1–G4, G12)

118 matrices, 708 warm cells, commit ac54bb447c4d, nodes c27. Ratios are cuSPARSE-best ÷ X (> 1: X faster), geomean over cells.

## G1 · same-run headline (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| all | 708 | 0.985 | 289/108/311 | 0.645 | 0.964 | 0.630 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| held-out | 162 | 1.013 | 86/20/56 | 0.705 | 0.997 | 0.663 | nan | nan |
| in-sample | 546 | 0.977 | 203/88/255 | 0.628 | 0.954 | 0.620 | nan | nan |

## G2 · oracle gap: FS search minimum vs HP27 (warm, cross-run)

- cells in both: 705 of 708
- FS min ÷ HP27 auto time: **2.546** (1 = auto reaches the search optimum; includes cross-run drift)
- drift control, FS ÷ HP27 cuSPARSE-best: 3.817
- drift-corrected oracle gap (auto ÷ search min, ÷ control): **1.499**
- search headline (cuSPARSE ÷ search min, both FS): 1.476

  - held-out: 159 cells, drift-corrected gap 1.288
  - in-sample: 546 cells, drift-corrected gap 1.566

## G3 · warm vs cold (L2 flushed) vs CUDA graph

| mode | cells | auto ÷ cuSPARSE | W/T/L | paper | confirmed |
|---|---|---|---|---|---|
| cold | 708 | 1.011 | 349/57/302 | 0.646 | nan |
| graph | 708 | 0.983 | 313/28/367 | 0.630 | nan |
| warm | 708 | 0.985 | 289/108/311 | 0.630 | nan |

- auto vs cuSPARSE call changes from warm to cold on **25.1%** of (matrix, N) (178 of 708); accept rule: report leads with both if > 10 %.

- auto vs cuSPARSE call changes from warm to graph on **14.5%** of (matrix, N) (103 of 708); accept rule: report leads with both if > 10 %.
- cold ÷ warm time: auto 1.125, cuSPARSE-best 1.154
- graph ÷ warm time: auto 1.007, cuSPARSE-best 1.004

auto ÷ cuSPARSE by N:

| N | cold | graph | warm |
|---|---|---|---|
| 16 | 1.127 | 1.047 | 1.049 |
| 32 | 1.027 | 0.971 | 0.977 |
| 64 | 0.968 | 0.960 | 0.959 |
| 128 | 0.968 | 0.953 | 0.959 |
| 256 | 1.002 | 0.988 | 0.988 |
| 512 | 0.980 | 0.981 | 0.983 |

## G4 · clock / throttle sensitivity (warm)

- rows with a throttle flag: 6265 of 12031 (52.1%); values [0.0, 4.0] (4 = SW power cap)
- SM clock (row averages): 1057–2347 MHz, median 2227

| auto row flagged | cuSPARSE-best row flagged | cells | auto ÷ cuSPARSE |
|---|---|---|---|
| False | False | 171 | 0.975 |
| False | True | 36 | 0.993 |
| True | False | 99 | 0.931 |
| True | True | 402 | 1.003 |

- all cells 0.9853; cells with neither row flagged 0.9747 (171 cells); accept if they differ by < 1 %
- clock ratio auto ÷ cuSPARSE row: p5 / p50 / p95 = 0.660 / 0.976 / 1.074; corr(log speed ratio, log clock ratio) = 0.11
- clock-normalised bound (time × clock, i.e. as if fully compute-bound): 0.8933

| family | cells | all | neither flagged (cells) |
|---|---|---|---|
| gnn | 18 | 1.066 | 1.061 (15) |
| grid | 252 | 0.970 | 0.943 (6) |
| paper_er | 18 | 0.958 | 0.366 (1) |
| rmat | 18 | 0.942 | 0.857 (1) |
| size | 18 | 0.990 | 1.256 (2) |
| snap | 384 | 0.995 | 0.972 (146) |

## G12 · per family (warm)

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| gnn | 18 | 1.066 | 14/1/3 | 1.081 | 1.193 | 1.131 | nan | nan |
| grid | 252 | 0.970 | 80/60/112 | 0.546 | 0.983 | 0.553 | nan | nan |
| paper_er | 18 | 0.958 | 11/1/6 | 1.069 | 0.875 | 1.096 | nan | nan |
| rmat | 18 | 0.942 | 4/4/10 | 0.431 | 0.999 | 0.382 | nan | nan |
| size | 18 | 0.990 | 6/4/8 | 0.924 | 0.895 | 0.930 | nan | nan |
| snap | 384 | 0.995 | 174/38/172 | 0.687 | 0.948 | 0.654 | nan | nan |

| group | cells | auto ÷ cuSPARSE | W/T/L | selector | rulebook | paper | tuned (Z1 min) | confirmed |
|---|---|---|---|---|---|---|---|---|
| real graphs only | 402 | 0.998 | 188/39/175 | 0.701 | 0.958 | 0.670 | nan | nan |

cuSPARSE-best algorithm (warm): cusparse_csr_alg3 407, cusparse_default 219, cusparse_csr_alg2 67, cusparse_csr_alg1 15
