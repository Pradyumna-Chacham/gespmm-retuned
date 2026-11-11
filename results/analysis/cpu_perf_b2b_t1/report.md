# B1 CPU profiling
Inputs: `results/raw/B2b_t1` (perf.csv, cpu_*.csv).

Events with no count (unsupported on this node): LLC-loads, LLC-load-misses.

## Counters per multiply (delta of K=Kc minus K=0, divided by Kc)

| matrix | N | variant | ipc | instr_per_nnzcol | l1_miss_rate | llc_miss_rate | l1_miss_per_nnzcol | llc_miss_per_nnzcol | branch_miss_per_row |
|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | mkl | 5.76 | 1.77 | 0.181 |  | 0.0896 |  | 0.000676 |
| cora | 16 | omp:static:0 | 3.92 | 1.94 | 0.102 |  | 0.0926 |  | 0.000302 |
| cora | 16 | omp:static:0+pk4 | 3.92 | 1.75 | 0.108 |  | 0.0968 |  | 0.00166 |
| cora | 16 | serial | 4.06 | 1.98 | 0.103 |  | 0.0926 |  | 0.00015 |
| email-EuAll | 16 | mkl | 2.72 | 2.73 | 0.152 |  | 0.132 |  | 0.402 |
| email-EuAll | 16 | omp:static:0 | 2.23 | 3.07 | 0.0622 |  | 0.133 |  | 0.321 |
| email-EuAll | 16 | omp:static:0+pk4 | 2.03 | 2.34 | 0.0789 |  | 0.136 |  | 0.433 |
| email-EuAll | 16 | serial | 2.44 | 3.27 | 0.0711 |  | 0.133 |  | 0.324 |
| grid_d4_cov0 | 16 | mkl | 4.12 | 1.88 | 0.292 |  | 0.151 |  | 0.00127 |
| grid_d4_cov0 | 16 | omp:static:0 | 2.42 | 1.58 | 0.197 |  | 0.151 |  | 1.69e-05 |
| grid_d4_cov0 | 16 | omp:static:0+pk4 | 1.69 | 0.996 | 0.242 |  | 0.151 |  | 0.000752 |
| grid_d4_cov0 | 16 | serial | 2.56 | 1.61 | 0.208 |  | 0.151 |  | 1.58e-05 |
| grid_d4_cov4 | 16 | mkl | 2.08 | 1.79 | 0.255 |  | 0.151 |  | 1.08 |
| grid_d4_cov4 | 16 | omp:static:0 | 1.43 | 1.67 | 0.107 |  | 0.157 |  | 1.15 |
| grid_d4_cov4 | 16 | omp:static:0+pk4 | 1.53 | 1.62 | 0.146 |  | 0.168 |  | 1.28 |
| grid_d4_cov4 | 16 | serial | 1.56 | 1.72 | 0.128 |  | 0.157 |  | 1.15 |
| roadNet-CA | 16 | mkl | 1.24 | 2.14 | 0.116 |  | 0.075 |  | 0.533 |
| roadNet-CA | 16 | omp:static:0 | 1.38 | 3.65 | 0.0401 |  | 0.0799 |  | 0.612 |
| roadNet-CA | 16 | omp:static:0+pk4 | 0.955 | 1.61 | 0.0678 |  | 0.0754 |  | 0.621 |
| roadNet-CA | 16 | serial | 1.4 | 3.71 | 0.0421 |  | 0.0794 |  | 0.615 |
| web-Google | 16 | mkl | 0.961 | 1.66 | 0.284 |  | 0.145 |  | 1.03 |
| web-Google | 16 | omp:static:0 | 0.81 | 1.51 | 0.153 |  | 0.152 |  | 1.7 |
| web-Google | 16 | omp:static:0+pk4 | 0.835 | 1.61 | 0.166 |  | 0.167 |  | 1.91 |
| web-Google | 16 | serial | 0.83 | 1.55 | 0.158 |  | 0.152 |  | 1.7 |

## Each variant divided by MKL (same matrix, N)

| matrix | N | variant | cycles_vs_mkl | instructions_vs_mkl | ipc_vs_mkl | instr_per_nnzcol_vs_mkl | l1_miss_rate_vs_mkl | llc_miss_rate_vs_mkl | l1_miss_per_nnzcol_vs_mkl | llc_miss_per_nnzcol_vs_mkl | branch-misses_vs_mkl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| cora | 16 | omp:static:0 | 1.61 | 1.1 | 0.681 | 1.1 | 0.561 |  | 1.03 |  | 0.447 |
| cora | 16 | omp:static:0+pk4 | 1.46 | 0.991 | 0.68 | 0.991 | 0.597 |  | 1.08 |  | 2.46 |
| cora | 16 | serial | 1.59 | 1.12 | 0.705 | 1.12 | 0.57 |  | 1.03 |  | 0.223 |
| email-EuAll | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| email-EuAll | 16 | omp:static:0 | 1.37 | 1.12 | 0.82 | 1.12 | 0.41 |  | 1.01 |  | 0.8 |
| email-EuAll | 16 | omp:static:0+pk4 | 1.15 | 0.857 | 0.746 | 0.857 | 0.52 |  | 1.03 |  | 1.08 |
| email-EuAll | 16 | serial | 1.34 | 1.2 | 0.895 | 1.2 | 0.469 |  | 1.01 |  | 0.806 |
| grid_d4_cov0 | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov0 | 16 | omp:static:0 | 1.44 | 0.842 | 0.586 | 0.842 | 0.675 |  | 0.994 |  | 0.0133 |
| grid_d4_cov0 | 16 | omp:static:0+pk4 | 1.3 | 0.531 | 0.409 | 0.531 | 0.829 |  | 0.997 |  | 0.592 |
| grid_d4_cov0 | 16 | serial | 1.38 | 0.858 | 0.621 | 0.858 | 0.712 |  | 0.995 |  | 0.0125 |
| grid_d4_cov4 | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov4 | 16 | omp:static:0 | 1.35 | 0.928 | 0.685 | 0.928 | 0.418 |  | 1.04 |  | 1.07 |
| grid_d4_cov4 | 16 | omp:static:0+pk4 | 1.23 | 0.901 | 0.734 | 0.901 | 0.572 |  | 1.11 |  | 1.19 |
| grid_d4_cov4 | 16 | serial | 1.28 | 0.961 | 0.749 | 0.961 | 0.501 |  | 1.04 |  | 1.07 |
| roadNet-CA | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| roadNet-CA | 16 | omp:static:0 | 1.53 | 1.71 | 1.11 | 1.71 | 0.344 |  | 1.06 |  | 1.15 |
| roadNet-CA | 16 | omp:static:0+pk4 | 0.977 | 0.754 | 0.772 | 0.754 | 0.583 |  | 1.01 |  | 1.17 |
| roadNet-CA | 16 | serial | 1.54 | 1.73 | 1.13 | 1.73 | 0.361 |  | 1.06 |  | 1.15 |
| web-Google | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| web-Google | 16 | omp:static:0 | 1.08 | 0.907 | 0.843 | 0.907 | 0.539 |  | 1.05 |  | 1.65 |
| web-Google | 16 | omp:static:0+pk4 | 1.11 | 0.966 | 0.869 | 0.966 | 0.586 |  | 1.15 |  | 1.85 |
| web-Google | 16 | serial | 1.08 | 0.933 | 0.864 | 0.933 | 0.558 |  | 1.05 |  | 1.65 |

## Interpretation

Rules (vs MKL on the same matrix and N): instructions per nonzero-column > 1.5x -> code generation; LLC misses per nonzero-column > 1.25x -> B access locality; IPC < 1.5 with L1 miss rate < 0.1 and LLC misses per nonzero-column < 0.02 -> latency chain. Thresholds are constants at the top of cpu_perf.py.

- cora, N=16, mkl: none of the three rules fires
- cora, N=16, omp:static:0: none of the three rules fires
- cora, N=16, omp:static:0+pk4: none of the three rules fires
- cora, N=16, serial: none of the three rules fires
- email-EuAll, N=16, mkl: none of the three rules fires
- email-EuAll, N=16, omp:static:0: none of the three rules fires
- email-EuAll, N=16, omp:static:0+pk4: none of the three rules fires
- email-EuAll, N=16, serial: none of the three rules fires
- grid_d4_cov0, N=16, mkl: none of the three rules fires
- grid_d4_cov0, N=16, omp:static:0: none of the three rules fires
- grid_d4_cov0, N=16, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov0, N=16, serial: none of the three rules fires
- grid_d4_cov4, N=16, mkl: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov4, N=16, serial: none of the three rules fires
- roadNet-CA, N=16, mkl: none of the three rules fires
- roadNet-CA, N=16, omp:static:0: code generation (1.71x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, omp:static:0+pk4: none of the three rules fires
- roadNet-CA, N=16, serial: code generation (1.73x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- web-Google, N=16, mkl: none of the three rules fires
- web-Google, N=16, omp:static:0: none of the three rules fires
- web-Google, N=16, omp:static:0+pk4: none of the three rules fires
- web-Google, N=16, serial: none of the three rules fires

## Geomean time (ms) over matrices, per N

| variant | 16 | 32 |
|---|---|---|
| mkl | 2.44 | 7.12 |
| omp:static:0 | 3.41 | 9.24 |
| omp:static:0+pk4 | 2.96 | 6.3 |
| serial | 3.34 | 8.74 |

## Ratios of geomean times (below 1 = the numerator is faster)

| ablation | 16 | 32 |
|---|---|---|
| omp:static:0+pk4 / omp:static:0 | 0.868 | 0.682 |
| omp:static:0 / mkl | 1.4 | 1.3 |
| omp:static:0+pk4 / mkl | 1.21 | 0.885 |
| serial / mkl | 1.37 | 1.23 |

## Keep rule for `+pk<R>` (N = 16, 32; ratio = variant / base time per matrix)

| variant | N | matrices | geomean ratio | worst ratio | faster on all | keep rule |
|---|---|---|---|---|---|---|
| omp:static:0+pk4 | 16 | 6 | 0.868 | 1.02 | False | True |
| omp:static:0+pk4 | 32 | 6 | 0.682 | 1.02 | False | False |

## Per-matrix times (ms)

| matrix | variant | 16 | 32 |
|---|---|---|---|
| cora | mkl | 0.0158 | 0.0392 |
| cora | omp:static:0 | 0.0256 | 0.0502 |
| cora | omp:static:0+pk4 | 0.023 | 0.0408 |
| cora | serial | 0.0253 | 0.048 |
| email-EuAll | mkl | 1.57 | 3.5 |
| email-EuAll | omp:static:0 | 2.21 | 5.23 |
| email-EuAll | omp:static:0+pk4 | 1.93 | 3.79 |
| email-EuAll | serial | 2.1 | 5.09 |
| grid_d4_cov0 | mkl | 1.88 | 14.7 |
| grid_d4_cov0 | omp:static:0 | 2.71 | 20.5 |
| grid_d4_cov0 | omp:static:0+pk4 | 2.56 | 7.9 |
| grid_d4_cov0 | serial | 2.63 | 16.9 |
| grid_d4_cov4 | mkl | 3.59 | 15 |
| grid_d4_cov4 | omp:static:0 | 4.82 | 15.7 |
| grid_d4_cov4 | omp:static:0+pk4 | 4.29 | 13.1 |
| grid_d4_cov4 | serial | 4.63 | 15.5 |
| roadNet-CA | mkl | 37.2 | 60.7 |
| roadNet-CA | omp:static:0 | 57 | 102 |
| roadNet-CA | omp:static:0+pk4 | 36.1 | 53.2 |
| roadNet-CA | serial | 57.2 | 100 |
| web-Google | mkl | 34.4 | 71.1 |
| web-Google | omp:static:0 | 37.7 | 72.3 |
| web-Google | omp:static:0+pk4 | 38.4 | 74 |
| web-Google | serial | 37.2 | 69.9 |
