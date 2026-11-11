# B1 CPU profiling
Inputs: `/Volumes/New Volume F/ParallelSysProject/gespmm-retuned/results/raw/B1` (perf.csv, cpu_*.csv).

Events with no count (unsupported on this node): LLC-loads, LLC-load-misses.

## Counters per multiply (delta of K=Kc minus K=0, divided by Kc)

| matrix | N | variant | ipc | instr_per_nnzcol | l1_miss_rate | llc_miss_rate | l1_miss_per_nnzcol | llc_miss_per_nnzcol | branch_miss_per_row |
|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | merge | 2.17 | 3.18 | 0.0401 |  | 0.0636 |  | 0.0112 |
| cora | 16 | merge:16 | 0.804 | 5.05 | 0.0508 |  | 0.127 |  | 0.262 |
| cora | 16 | merge:4 | 1.27 | 3.83 | 0.0479 |  | 0.0922 |  | 0.0585 |
| cora | 16 | mkl | 2.62 | 2.19 | 0.0798 |  | 0.0588 |  | 0.00687 |
| cora | 16 | omp:dynamic:64 | 1.67 | 3.14 | 0.0523 |  | 0.0821 |  | 0.0343 |
| cora | 16 | omp:dynamic:64+pf8 | 1.65 | 2.92 | 0.0567 |  | 0.0797 |  | 0.0356 |
| cora | 16 | omp:static:0 | 2.36 | 2.85 | 0.0438 |  | 0.0618 |  | 0.0107 |
| cora | 512 | merge | 1.24 | 0.689 | 0.171 |  | 0.0889 |  | 0.446 |
| cora | 512 | merge:16 | 0.943 | 1 | 0.138 |  | 0.0961 |  | 1.38 |
| cora | 512 | merge:4 | 1.13 | 0.694 | 0.172 |  | 0.0915 |  | 1.08 |
| cora | 512 | mkl | 4.58 | 1.73 | 0.167 |  | 0.0899 |  | 1.26 |
| cora | 512 | omp:dynamic:64 | 1.25 | 0.598 | 0.188 |  | 0.0894 |  | 0.944 |
| cora | 512 | omp:dynamic:64+pf8 | 1.35 | 0.664 | 0.185 |  | 0.0906 |  | 1.3 |
| cora | 512 | omp:static:0 | 1.4 | 0.582 | 0.192 |  | 0.0881 |  | 0.42 |
| email-EuAll | 16 | merge | 2.98 | 5.22 | 0.0479 |  | 0.134 |  | 0.169 |
| email-EuAll | 16 | merge:16 | 2.78 | 5 | 0.0513 |  | 0.139 |  | 0.317 |
| email-EuAll | 16 | merge:4 | 2.82 | 5.09 | 0.0492 |  | 0.136 |  | 0.299 |
| email-EuAll | 16 | mkl | 4.66 | 2.87 | 0.164 |  | 0.132 |  | 0.00455 |
| email-EuAll | 16 | omp:dynamic:64 | 1.54 | 4.69 | 0.0584 |  | 0.156 |  | 0.335 |
| email-EuAll | 16 | omp:dynamic:64+pf8 | 1.54 | 4.61 | 0.0588 |  | 0.154 |  | 0.351 |
| email-EuAll | 16 | omp:static:0 | 2.23 | 5.34 | 0.0456 |  | 0.134 |  | 0.173 |
| email-EuAll | 512 | merge | 0.557 | 1.34 | 0.15 |  | 0.149 |  | 0.435 |
| email-EuAll | 512 | merge:16 | 0.718 | 1.13 | 0.167 |  | 0.148 |  | 0.452 |
| email-EuAll | 512 | merge:4 | 0.733 | 1.16 | 0.163 |  | 0.148 |  | 0.449 |
| email-EuAll | 512 | mkl | 0.948 | 3.29 | 0.131 |  | 0.167 |  | 0.537 |
| email-EuAll | 512 | omp:dynamic:64 | 0.717 | 1.08 | 0.172 |  | 0.149 |  | 0.474 |
| email-EuAll | 512 | omp:dynamic:64+pf8 | 0.645 | 1.17 | 0.162 |  | 0.145 |  | 0.51 |
| email-EuAll | 512 | omp:static:0 | 0.645 | 2.23 | 0.0988 |  | 0.147 |  | 0.53 |
| roadNet-CA | 16 | merge | 1.46 | 4.72 | 0.0325 |  | 0.0799 |  | 0.595 |
| roadNet-CA | 16 | merge:16 | 1.37 | 4.66 | 0.0334 |  | 0.0808 |  | 0.613 |
| roadNet-CA | 16 | merge:4 | 1.33 | 4.81 | 0.032 |  | 0.0802 |  | 0.611 |
| roadNet-CA | 16 | mkl | 1.16 | 2.29 | 0.104 |  | 0.0751 |  | 0.522 |
| roadNet-CA | 16 | omp:dynamic:64 | 1.08 | 4.43 | 0.0454 |  | 0.111 |  | 0.64 |
| roadNet-CA | 16 | omp:dynamic:64+pf8 | 0.868 | 3.08 | 0.0575 |  | 0.101 |  | 0.543 |
| roadNet-CA | 16 | omp:static:0 | 1.41 | 4.44 | 0.0331 |  | 0.0798 |  | 0.595 |
| roadNet-CA | 512 | merge | 0.599 | 0.803 | 0.143 |  | 0.084 |  | 0.558 |
| roadNet-CA | 512 | merge:16 | 0.604 | 0.791 | 0.144 |  | 0.084 |  | 0.552 |
| roadNet-CA | 512 | merge:4 | 0.602 | 0.82 | 0.141 |  | 0.084 |  | 0.555 |
| roadNet-CA | 512 | mkl | 1.51 | 1.97 | 0.129 |  | 0.0784 |  | 0.549 |
| roadNet-CA | 512 | omp:dynamic:64 | 0.586 | 0.765 | 0.151 |  | 0.0862 |  | 0.572 |
| roadNet-CA | 512 | omp:dynamic:64+pf8 | 0.588 | 0.842 | 0.148 |  | 0.0889 |  | 0.587 |
| roadNet-CA | 512 | omp:static:0 | 0.597 | 0.784 | 0.145 |  | 0.0839 |  | 0.55 |
| web-Google | 16 | merge | 0.995 | 2.03 | 0.127 |  | 0.153 |  | 1.65 |
| web-Google | 16 | merge:16 | 0.96 | 2.04 | 0.125 |  | 0.154 |  | 1.69 |
| web-Google | 16 | merge:4 | 0.976 | 2.04 | 0.126 |  | 0.153 |  | 1.71 |
| web-Google | 16 | mkl | 1.02 | 1.7 | 0.274 |  | 0.145 |  | 1 |
| web-Google | 16 | omp:dynamic:64 | 0.782 | 1.94 | 0.128 |  | 0.159 |  | 1.71 |
| web-Google | 16 | omp:dynamic:64+pf8 | 0.784 | 2.04 | 0.125 |  | 0.151 |  | 1.61 |
| web-Google | 16 | omp:static:0 | 0.957 | 1.93 | 0.126 |  | 0.153 |  | 1.65 |
| web-Google | 512 | merge | 0.371 | 0.458 | 0.23 |  | 0.0905 |  | 1.7 |
| web-Google | 512 | merge:16 | 0.37 | 0.458 | 0.23 |  | 0.0905 |  | 1.71 |
| web-Google | 512 | merge:4 | 0.374 | 0.46 | 0.229 |  | 0.0905 |  | 1.71 |
| web-Google | 512 | mkl | 1.02 | 1.59 | 0.219 |  | 0.105 |  | 1.55 |
| web-Google | 512 | omp:dynamic:64 | 0.372 | 0.446 | 0.234 |  | 0.0908 |  | 1.73 |
| web-Google | 512 | omp:dynamic:64+pf8 | 0.432 | 0.532 | 0.228 |  | 0.0924 |  | 1.88 |
| web-Google | 512 | omp:static:0 | 0.37 | 0.459 | 0.23 |  | 0.0909 |  | 1.69 |

## Each variant divided by MKL (same matrix, N)

| matrix | N | variant | cycles_vs_mkl | instructions_vs_mkl | ipc_vs_mkl | instr_per_nnzcol_vs_mkl | l1_miss_rate_vs_mkl | llc_miss_rate_vs_mkl | l1_miss_per_nnzcol_vs_mkl | llc_miss_per_nnzcol_vs_mkl | branch-misses_vs_mkl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | merge | 1.75 | 1.45 | 0.829 | 1.45 | 0.503 |  | 1.08 |  | 1.63 |
| cora | 16 | merge:16 | 7.52 | 2.31 | 0.307 | 2.31 | 0.637 |  | 2.16 |  | 38.1 |
| cora | 16 | merge:4 | 3.6 | 1.75 | 0.486 | 1.75 | 0.6 |  | 1.57 |  | 8.52 |
| cora | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| cora | 16 | omp:dynamic:64 | 2.24 | 1.43 | 0.638 | 1.43 | 0.656 |  | 1.4 |  | 4.99 |
| cora | 16 | omp:dynamic:64+pf8 | 2.11 | 1.33 | 0.631 | 1.33 | 0.711 |  | 1.36 |  | 5.18 |
| cora | 16 | omp:static:0 | 1.44 | 1.3 | 0.902 | 1.3 | 0.549 |  | 1.05 |  | 1.56 |
| cora | 512 | merge | 1.47 | 0.398 | 0.271 | 0.398 | 1.03 |  | 0.989 |  | 0.355 |
| cora | 512 | merge:16 | 2.8 | 0.578 | 0.206 | 0.578 | 0.826 |  | 1.07 |  | 1.1 |
| cora | 512 | merge:4 | 1.63 | 0.401 | 0.246 | 0.401 | 1.03 |  | 1.02 |  | 0.859 |
| cora | 512 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| cora | 512 | omp:dynamic:64 | 1.26 | 0.346 | 0.273 | 0.346 | 1.13 |  | 0.994 |  | 0.751 |
| cora | 512 | omp:dynamic:64+pf8 | 1.3 | 0.384 | 0.296 | 0.384 | 1.11 |  | 1.01 |  | 1.04 |
| cora | 512 | omp:static:0 | 1.1 | 0.336 | 0.306 | 0.336 | 1.15 |  | 0.98 |  | 0.334 |
| email-EuAll | 16 | merge | 2.85 | 1.82 | 0.64 | 1.82 | 0.291 |  | 1.02 |  | 37.1 |
| email-EuAll | 16 | merge:16 | 2.92 | 1.75 | 0.597 | 1.75 | 0.312 |  | 1.06 |  | 69.6 |
| email-EuAll | 16 | merge:4 | 2.94 | 1.78 | 0.605 | 1.78 | 0.299 |  | 1.03 |  | 65.6 |
| email-EuAll | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| email-EuAll | 16 | omp:dynamic:64 | 4.96 | 1.64 | 0.33 | 1.64 | 0.355 |  | 1.19 |  | 73.6 |
| email-EuAll | 16 | omp:dynamic:64+pf8 | 4.87 | 1.61 | 0.331 | 1.61 | 0.358 |  | 1.17 |  | 77.2 |
| email-EuAll | 16 | omp:static:0 | 3.9 | 1.86 | 0.478 | 1.86 | 0.277 |  | 1.02 |  | 37.9 |
| email-EuAll | 512 | merge | 0.691 | 0.406 | 0.587 | 0.406 | 1.15 |  | 0.892 |  | 0.81 |
| email-EuAll | 512 | merge:16 | 0.453 | 0.343 | 0.757 | 0.343 | 1.28 |  | 0.886 |  | 0.843 |
| email-EuAll | 512 | merge:4 | 0.458 | 0.353 | 0.773 | 0.353 | 1.25 |  | 0.887 |  | 0.838 |
| email-EuAll | 512 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| email-EuAll | 512 | omp:dynamic:64 | 0.434 | 0.328 | 0.756 | 0.328 | 1.32 |  | 0.892 |  | 0.884 |
| email-EuAll | 512 | omp:dynamic:64+pf8 | 0.524 | 0.357 | 0.68 | 0.357 | 1.24 |  | 0.866 |  | 0.95 |
| email-EuAll | 512 | omp:static:0 | 0.997 | 0.678 | 0.68 | 0.678 | 0.756 |  | 0.879 |  | 0.989 |
| roadNet-CA | 16 | merge | 1.64 | 2.06 | 1.26 | 2.06 | 0.313 |  | 1.06 |  | 1.14 |
| roadNet-CA | 16 | merge:16 | 1.72 | 2.04 | 1.18 | 2.04 | 0.321 |  | 1.08 |  | 1.17 |
| roadNet-CA | 16 | merge:4 | 1.84 | 2.1 | 1.14 | 2.1 | 0.308 |  | 1.07 |  | 1.17 |
| roadNet-CA | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| roadNet-CA | 16 | omp:dynamic:64 | 2.07 | 1.94 | 0.936 | 1.94 | 0.437 |  | 1.47 |  | 1.23 |
| roadNet-CA | 16 | omp:dynamic:64+pf8 | 1.79 | 1.34 | 0.749 | 1.34 | 0.553 |  | 1.35 |  | 1.04 |
| roadNet-CA | 16 | omp:static:0 | 1.59 | 1.94 | 1.22 | 1.94 | 0.318 |  | 1.06 |  | 1.14 |
| roadNet-CA | 512 | merge | 1.03 | 0.407 | 0.396 | 0.407 | 1.1 |  | 1.07 |  | 1.02 |
| roadNet-CA | 512 | merge:16 | 1.01 | 0.401 | 0.399 | 0.401 | 1.12 |  | 1.07 |  | 1 |
| roadNet-CA | 512 | merge:4 | 1.05 | 0.416 | 0.397 | 0.416 | 1.09 |  | 1.07 |  | 1.01 |
| roadNet-CA | 512 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| roadNet-CA | 512 | omp:dynamic:64 | 1 | 0.388 | 0.387 | 0.388 | 1.17 |  | 1.1 |  | 1.04 |
| roadNet-CA | 512 | omp:dynamic:64+pf8 | 1.1 | 0.427 | 0.388 | 0.427 | 1.15 |  | 1.13 |  | 1.07 |
| roadNet-CA | 512 | omp:static:0 | 1.01 | 0.398 | 0.394 | 0.398 | 1.12 |  | 1.07 |  | 1 |
| web-Google | 16 | merge | 1.22 | 1.19 | 0.979 | 1.19 | 0.462 |  | 1.06 |  | 1.64 |
| web-Google | 16 | merge:16 | 1.27 | 1.2 | 0.944 | 1.2 | 0.457 |  | 1.06 |  | 1.69 |
| web-Google | 16 | merge:4 | 1.25 | 1.2 | 0.96 | 1.2 | 0.459 |  | 1.06 |  | 1.71 |
| web-Google | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| web-Google | 16 | omp:dynamic:64 | 1.48 | 1.14 | 0.77 | 1.14 | 0.467 |  | 1.1 |  | 1.71 |
| web-Google | 16 | omp:dynamic:64+pf8 | 1.55 | 1.2 | 0.772 | 1.2 | 0.456 |  | 1.04 |  | 1.61 |
| web-Google | 16 | omp:static:0 | 1.21 | 1.14 | 0.941 | 1.14 | 0.459 |  | 1.06 |  | 1.65 |
| web-Google | 512 | merge | 0.791 | 0.288 | 0.364 | 0.288 | 1.05 |  | 0.86 |  | 1.09 |
| web-Google | 512 | merge:16 | 0.794 | 0.288 | 0.362 | 0.288 | 1.05 |  | 0.86 |  | 1.1 |
| web-Google | 512 | merge:4 | 0.79 | 0.289 | 0.366 | 0.289 | 1.05 |  | 0.86 |  | 1.1 |
| web-Google | 512 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| web-Google | 512 | omp:dynamic:64 | 0.77 | 0.281 | 0.365 | 0.281 | 1.07 |  | 0.863 |  | 1.11 |
| web-Google | 512 | omp:dynamic:64+pf8 | 0.79 | 0.334 | 0.423 | 0.334 | 1.04 |  | 0.878 |  | 1.21 |
| web-Google | 512 | omp:static:0 | 0.795 | 0.288 | 0.363 | 0.288 | 1.05 |  | 0.863 |  | 1.09 |

## Interpretation

Rules (vs MKL on the same matrix and N): instructions per nonzero-column > 1.5x -> code generation; LLC misses per nonzero-column > 1.25x -> B access locality; IPC < 1.5 with L1 miss rate < 0.1 and LLC misses per nonzero-column < 0.02 -> latency chain. Thresholds are constants at the top of cpu_perf.py.

- cora, N=16, merge: none of the three rules fires
- cora, N=16, merge:16: code generation (2.31x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- cora, N=16, merge:4: code generation (1.75x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- cora, N=16, mkl: none of the three rules fires
- cora, N=16, omp:dynamic:64: none of the three rules fires
- cora, N=16, omp:dynamic:64+pf8: none of the three rules fires
- cora, N=16, omp:static:0: none of the three rules fires
- cora, N=512, merge: none of the three rules fires
- cora, N=512, merge:16: none of the three rules fires
- cora, N=512, merge:4: none of the three rules fires
- cora, N=512, mkl: none of the three rules fires
- cora, N=512, omp:dynamic:64: none of the three rules fires
- cora, N=512, omp:dynamic:64+pf8: none of the three rules fires
- cora, N=512, omp:static:0: none of the three rules fires
- email-EuAll, N=16, merge: code generation (1.82x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=16, merge:16: code generation (1.75x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=16, merge:4: code generation (1.78x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=16, mkl: none of the three rules fires
- email-EuAll, N=16, omp:dynamic:64: code generation (1.64x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=16, omp:dynamic:64+pf8: code generation (1.61x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=16, omp:static:0: code generation (1.86x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=512, merge: none of the three rules fires
- email-EuAll, N=512, merge:16: none of the three rules fires
- email-EuAll, N=512, merge:4: none of the three rules fires
- email-EuAll, N=512, mkl: none of the three rules fires
- email-EuAll, N=512, omp:dynamic:64: none of the three rules fires
- email-EuAll, N=512, omp:dynamic:64+pf8: none of the three rules fires
- email-EuAll, N=512, omp:static:0: none of the three rules fires
- roadNet-CA, N=16, merge: code generation (2.06x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, merge:16: code generation (2.04x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, merge:4: code generation (2.10x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, mkl: none of the three rules fires
- roadNet-CA, N=16, omp:dynamic:64: code generation (1.94x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, omp:dynamic:64+pf8: none of the three rules fires
- roadNet-CA, N=16, omp:static:0: code generation (1.94x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=512, merge: none of the three rules fires
- roadNet-CA, N=512, merge:16: none of the three rules fires
- roadNet-CA, N=512, merge:4: none of the three rules fires
- roadNet-CA, N=512, mkl: none of the three rules fires
- roadNet-CA, N=512, omp:dynamic:64: none of the three rules fires
- roadNet-CA, N=512, omp:dynamic:64+pf8: none of the three rules fires
- roadNet-CA, N=512, omp:static:0: none of the three rules fires
- web-Google, N=16, merge: none of the three rules fires
- web-Google, N=16, merge:16: none of the three rules fires
- web-Google, N=16, merge:4: none of the three rules fires
- web-Google, N=16, mkl: none of the three rules fires
- web-Google, N=16, omp:dynamic:64: none of the three rules fires
- web-Google, N=16, omp:dynamic:64+pf8: none of the three rules fires
- web-Google, N=16, omp:static:0: none of the three rules fires
- web-Google, N=512, merge: none of the three rules fires
- web-Google, N=512, merge:16: none of the three rules fires
- web-Google, N=512, merge:4: none of the three rules fires
- web-Google, N=512, mkl: none of the three rules fires
- web-Google, N=512, omp:dynamic:64: none of the three rules fires
- web-Google, N=512, omp:dynamic:64+pf8: none of the three rules fires
- web-Google, N=512, omp:static:0: none of the three rules fires

## Geomean time (ms) over matrices, per N

| variant | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| merge | 0.366 | 0.632 | 0.886 | 1.88 | 4.45 | 7.61 |
| merge:16 | 0.555 | 0.898 | 1.28 | 2.52 | 4.98 | 9.26 |
| merge:4 | 0.456 | 0.759 | 1.1 | 2.18 | 4.47 | 8.26 |
| mkl | 0.203 | 0.382 | 0.965 | 2.09 | 4.43 | 8.52 |
| omp:dynamic:64 | 0.491 | 0.751 | 0.994 | 2 | 4.15 | 7.72 |
| omp:dynamic:64+pf8 | 0.461 | 0.722 | 1.03 | 2.05 | 4.39 | 8.15 |
| omp:static:0 | 0.372 | 0.694 | 0.966 | 1.96 | 4.51 | 8.34 |

## Ratios of geomean times (below 1 = the numerator is faster)

| ablation | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| omp:dynamic:64+pf8 / omp:dynamic:64 | 0.939 | 0.962 | 1.04 | 1.03 | 1.06 | 1.06 |
| merge:4 / merge | 1.25 | 1.2 | 1.24 | 1.16 | 1.01 | 1.09 |
| merge:16 / merge | 1.52 | 1.42 | 1.45 | 1.34 | 1.12 | 1.22 |
| merge / mkl | 1.8 | 1.66 | 0.918 | 0.902 | 1 | 0.893 |
| merge:16 / mkl | 2.73 | 2.35 | 1.33 | 1.21 | 1.12 | 1.09 |
| merge:4 / mkl | 2.24 | 1.99 | 1.14 | 1.05 | 1.01 | 0.969 |
| omp:dynamic:64 / mkl | 2.42 | 1.97 | 1.03 | 0.957 | 0.936 | 0.906 |
| omp:dynamic:64+pf8 / mkl | 2.27 | 1.89 | 1.07 | 0.983 | 0.99 | 0.956 |
| omp:static:0 / mkl | 1.83 | 1.82 | 1 | 0.941 | 1.02 | 0.979 |

## Per-matrix times (ms)

| matrix | variant | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|
| cora | merge | 0.00517 | 0.00754 | 0.00811 | 0.0142 | 0.0475 | 0.051 |
| cora | merge:16 | 0.0229 | 0.0275 | 0.0291 | 0.0448 | 0.0793 | 0.119 |
| cora | merge:4 | 0.0102 | 0.0125 | 0.0144 | 0.0232 | 0.0489 | 0.0736 |
| cora | mkl | 0.00285 | 0.00387 | 0.00662 | 0.0112 | 0.0279 | 0.0516 |
| cora | omp:dynamic:64 | 0.00606 | 0.00839 | 0.00871 | 0.0163 | 0.0364 | 0.0567 |
| cora | omp:dynamic:64+pf8 | 0.00525 | 0.00755 | 0.00965 | 0.0172 | 0.0407 | 0.0602 |
| cora | omp:static:0 | 0.00411 | 0.00667 | 0.00683 | 0.0116 | 0.0387 | 0.053 |
| email-EuAll | merge | 0.213 | 0.353 | 0.697 | 1.9 | 4.45 | 8.89 |
| email-EuAll | merge:16 | 0.241 | 0.401 | 0.865 | 1.99 | 4.29 | 8.43 |
| email-EuAll | merge:4 | 0.238 | 0.433 | 0.916 | 2.1 | 4.36 | 8.47 |
| email-EuAll | mkl | 0.0745 | 0.165 | 0.934 | 2.49 | 5.55 | 12 |
| email-EuAll | omp:dynamic:64 | 0.356 | 0.517 | 0.898 | 1.98 | 4.25 | 8.27 |
| email-EuAll | omp:dynamic:64+pf8 | 0.352 | 0.539 | 0.92 | 2.05 | 4.55 | 9 |
| email-EuAll | omp:static:0 | 0.29 | 0.586 | 1.15 | 2.78 | 5.76 | 12.3 |
| roadNet-CA | merge | 5.17 | 10 | 13 | 23.9 | 46.8 | 89.9 |
| roadNet-CA | merge:16 | 5.3 | 9.73 | 12.8 | 23.4 | 45.5 | 88.8 |
| roadNet-CA | merge:4 | 5.55 | 10.2 | 13.2 | 24 | 47.3 | 90.6 |
| roadNet-CA | mkl | 3.24 | 6.31 | 12.3 | 24 | 46 | 88.6 |
| roadNet-CA | omp:dynamic:64 | 7.09 | 11.3 | 14.1 | 25.3 | 48.9 | 92.9 |
| roadNet-CA | omp:dynamic:64+pf8 | 6.29 | 10.7 | 14.2 | 25.4 | 50.7 | 97.9 |
| roadNet-CA | omp:static:0 | 5.11 | 9.8 | 13 | 23.5 | 46.5 | 89.3 |
| web-Google | merge | 3.15 | 5.98 | 8.38 | 19.4 | 39.6 | 82.3 |
| web-Google | merge:16 | 3.25 | 6.07 | 8.45 | 19.5 | 39.6 | 82.3 |
| web-Google | merge:4 | 3.22 | 6.03 | 8.42 | 19.4 | 39.6 | 82.4 |
| web-Google | mkl | 2.47 | 5.27 | 11.4 | 28.1 | 54 | 96.1 |
| web-Google | omp:dynamic:64 | 3.8 | 6.49 | 8.86 | 19.4 | 39.2 | 81.4 |
| web-Google | omp:dynamic:64+pf8 | 3.89 | 6.27 | 9.07 | 19.7 | 39.4 | 83.1 |
| web-Google | omp:static:0 | 3.15 | 6.05 | 8.56 | 19.7 | 40.1 | 83.4 |
