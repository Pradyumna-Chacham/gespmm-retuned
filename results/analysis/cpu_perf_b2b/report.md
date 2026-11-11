# B1 CPU profiling
Inputs: `results/raw/B2b` (perf.csv, cpu_*.csv).

Events with no count (unsupported on this node): LLC-loads, LLC-load-misses.

## Counters per multiply (delta of K=Kc minus K=0, divided by Kc)

| matrix | N | variant | ipc | instr_per_nnzcol | l1_miss_rate | llc_miss_rate | l1_miss_per_nnzcol | llc_miss_per_nnzcol | branch_miss_per_row |
|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | merge | 1.98 | 2.78 | 0.0741 |  | 0.102 |  | 0.0122 |
| cora | 16 | merge+pk4 | 1.79 | 2.32 | 0.0897 |  | 0.107 |  | 0.00775 |
| cora | 16 | mkl | 2.62 | 2.19 | 0.135 |  | 0.099 |  | 0.00733 |
| cora | 16 | omp:dynamic:64 | 1.49 | 2.64 | 0.0912 |  | 0.119 |  | 0.0384 |
| cora | 16 | omp:dynamic:64+pk4 | 1.66 | 2.58 | 0.0769 |  | 0.104 |  | 0.0164 |
| cora | 16 | omp:static:0 | 1.98 | 2.54 | 0.0826 |  | 0.102 |  | 0.00869 |
| cora | 16 | omp:static:0+pk1 | 2.4 | 3.32 | 0.076 |  | 0.123 |  | 0.0192 |
| cora | 16 | omp:static:0+pk2 | 1.55 | 2.07 | 0.0939 |  | 0.101 |  | 0.0119 |
| cora | 16 | omp:static:0+pk4 | 1.92 | 2.32 | 0.0861 |  | 0.104 |  | 0.0102 |
| cora | 32 | merge | 2.08 | 2.03 | 0.0812 |  | 0.0926 |  | 0.0211 |
| cora | 32 | merge+pk4 | 2.14 | 1.82 | 0.102 |  | 0.0958 |  | 0.0142 |
| cora | 32 | mkl | 2.91 | 1.6 | 0.191 |  | 0.101 |  | 0.213 |
| cora | 32 | omp:dynamic:64 | 1.73 | 1.91 | 0.0917 |  | 0.0995 |  | 0.0733 |
| cora | 32 | omp:dynamic:64+pk4 | 1.78 | 1.97 | 0.0887 |  | 0.0946 |  | 0.0433 |
| cora | 32 | omp:static:0 | 2.02 | 1.91 | 0.0861 |  | 0.0923 |  | 0.0187 |
| cora | 32 | omp:static:0+pk1 | 2.54 | 2.71 | 0.0771 |  | 0.108 |  | 0.231 |
| cora | 32 | omp:static:0+pk2 | 2.03 | 1.49 | 0.114 |  | 0.0913 |  | 0.0116 |
| cora | 32 | omp:static:0+pk4 | 2.25 | 1.71 | 0.102 |  | 0.0947 |  | 0.0147 |
| email-EuAll | 16 | merge | 3.34 | 3.85 | 0.0657 |  | 0.133 |  | 0.124 |
| email-EuAll | 16 | merge+pk4 | 3.29 | 1.98 | 0.134 |  | 0.135 |  | 0.0028 |
| email-EuAll | 16 | mkl | 4.8 | 2.85 | 0.167 |  | 0.132 |  | 0.0045 |
| email-EuAll | 16 | omp:dynamic:64 | 1.24 | 3.26 | 0.071 |  | 0.156 |  | 0.336 |
| email-EuAll | 16 | omp:dynamic:64+pk4 | 1.65 | 2.41 | 0.0855 |  | 0.146 |  | 0.414 |
| email-EuAll | 16 | omp:static:0 | 1.93 | 3.96 | 0.0585 |  | 0.134 |  | 0.129 |
| email-EuAll | 16 | omp:static:0+pk1 | 1.84 | 3.1 | 0.092 |  | 0.137 |  | 0.0171 |
| email-EuAll | 16 | omp:static:0+pk2 | 1.81 | 2.74 | 0.0991 |  | 0.134 |  | 0.00545 |
| email-EuAll | 16 | omp:static:0+pk4 | 1.86 | 3.38 | 0.078 |  | 0.136 |  | 0.00618 |
| email-EuAll | 32 | merge | 2.66 | 3.03 | 0.0623 |  | 0.117 |  | 0.175 |
| email-EuAll | 32 | merge+pk4 | 2.78 | 1.6 | 0.135 |  | 0.118 |  | 0.00645 |
| email-EuAll | 32 | mkl | 3.31 | 2.25 | 0.176 |  | 0.122 |  | 0.0113 |
| email-EuAll | 32 | omp:dynamic:64 | 1.35 | 2.7 | 0.0672 |  | 0.126 |  | 0.34 |
| email-EuAll | 32 | omp:dynamic:64+pk4 | 1.36 | 1.62 | 0.106 |  | 0.123 |  | 0.434 |
| email-EuAll | 32 | omp:static:0 | 1.52 | 3.87 | 0.0481 |  | 0.117 |  | 0.186 |
| email-EuAll | 32 | omp:static:0+pk1 | 1.29 | 2.75 | 0.0793 |  | 0.12 |  | 0.0168 |
| email-EuAll | 32 | omp:static:0+pk2 | 1.5 | 3.14 | 0.0724 |  | 0.119 |  | 0.0148 |
| email-EuAll | 32 | omp:static:0+pk4 | 1.38 | 2.85 | 0.0741 |  | 0.119 |  | 0.0145 |
| grid_d4_cov0 | 16 | merge | 2.6 | 1.9 | 0.161 |  | 0.152 |  | 0.000487 |
| grid_d4_cov0 | 16 | merge+pk4 | 1.75 | 0.911 | 0.241 |  | 0.153 |  | 0.00286 |
| grid_d4_cov0 | 16 | mkl | 3.36 | 1.93 | 0.273 |  | 0.152 |  | 0.00259 |
| grid_d4_cov0 | 16 | omp:dynamic:64 | 1.25 | 1.66 | 0.201 |  | 0.162 |  | 0.0191 |
| grid_d4_cov0 | 16 | omp:dynamic:64+pk4 | 1.56 | 1.02 | 0.245 |  | 0.156 |  | 0.00601 |
| grid_d4_cov0 | 16 | omp:static:0 | 2.39 | 1.62 | 0.191 |  | 0.151 |  | 0.00034 |
| grid_d4_cov0 | 16 | omp:static:0+pk1 | 2.94 | 3.15 | 0.15 |  | 0.223 |  | 0.00302 |
| grid_d4_cov0 | 16 | omp:static:0+pk2 | 1.78 | 0.891 | 0.266 |  | 0.152 |  | 0.000719 |
| grid_d4_cov0 | 16 | omp:static:0+pk4 | 1.93 | 1.03 | 0.233 |  | 0.152 |  | 0.0026 |
| grid_d4_cov0 | 32 | merge | 0.606 | 1.42 | 0.135 |  | 0.117 |  | 0.000614 |
| grid_d4_cov0 | 32 | merge+pk4 | 0.693 | 0.637 | 0.252 |  | 0.12 |  | 0.0104 |
| grid_d4_cov0 | 32 | mkl | 0.865 | 1.47 | 0.279 |  | 0.123 |  | 0.00528 |
| grid_d4_cov0 | 32 | omp:dynamic:64 | 0.571 | 1.31 | 0.149 |  | 0.122 |  | 0.019 |
| grid_d4_cov0 | 32 | omp:dynamic:64+pk4 | 0.678 | 0.669 | 0.238 |  | 0.122 |  | 0.0129 |
| grid_d4_cov0 | 32 | omp:static:0 | 0.559 | 1.31 | 0.145 |  | 0.117 |  | 0.000929 |
| grid_d4_cov0 | 32 | omp:static:0+pk1 | 1.11 | 2.67 | 0.115 |  | 0.157 |  | 0.00321 |
| grid_d4_cov0 | 32 | omp:static:0+pk2 | 0.71 | 0.859 | 0.216 |  | 0.118 |  | 0.0122 |
| grid_d4_cov0 | 32 | omp:static:0+pk4 | 0.697 | 0.683 | 0.231 |  | 0.12 |  | 0.0111 |
| grid_d4_cov4 | 16 | merge | 2.12 | 1.94 | 0.134 |  | 0.159 |  | 0.563 |
| grid_d4_cov4 | 16 | merge+pk4 | 1.92 | 1.53 | 0.196 |  | 0.167 |  | 0.226 |
| grid_d4_cov4 | 16 | mkl | 3.19 | 1.84 | 0.278 |  | 0.152 |  | 0.0247 |
| grid_d4_cov4 | 16 | omp:dynamic:64 | 1.2 | 1.75 | 0.109 |  | 0.167 |  | 1.16 |
| grid_d4_cov4 | 16 | omp:dynamic:64+pk4 | 1.43 | 1.63 | 0.15 |  | 0.172 |  | 1.27 |
| grid_d4_cov4 | 16 | omp:static:0 | 1.72 | 1.74 | 0.125 |  | 0.158 |  | 0.589 |
| grid_d4_cov4 | 16 | omp:static:0+pk1 | 2.07 | 1.53 | 0.2 |  | 0.173 |  | 0.39 |
| grid_d4_cov4 | 16 | omp:static:0+pk2 | 2.04 | 1.42 | 0.212 |  | 0.164 |  | 0.14 |
| grid_d4_cov4 | 16 | omp:static:0+pk4 | 1.94 | 1.67 | 0.17 |  | 0.17 |  | 0.419 |
| grid_d4_cov4 | 32 | merge | 0.897 | 1.51 | 0.123 |  | 0.122 |  | 0.656 |
| grid_d4_cov4 | 32 | merge+pk4 | 0.924 | 1.29 | 0.159 |  | 0.128 |  | 0.638 |
| grid_d4_cov4 | 32 | mkl | 0.865 | 1.43 | 0.278 |  | 0.122 |  | 0.0435 |
| grid_d4_cov4 | 32 | omp:dynamic:64 | 0.688 | 1.4 | 0.12 |  | 0.126 |  | 1.15 |
| grid_d4_cov4 | 32 | omp:dynamic:64+pk4 | 0.801 | 1.25 | 0.146 |  | 0.13 |  | 1.31 |
| grid_d4_cov4 | 32 | omp:static:0 | 0.828 | 1.41 | 0.122 |  | 0.122 |  | 0.655 |
| grid_d4_cov4 | 32 | omp:static:0+pk1 | 0.875 | 1.22 | 0.171 |  | 0.13 |  | 0.539 |
| grid_d4_cov4 | 32 | omp:static:0+pk2 | 0.91 | 1.31 | 0.156 |  | 0.126 |  | 0.567 |
| grid_d4_cov4 | 32 | omp:static:0+pk4 | 0.917 | 1.27 | 0.155 |  | 0.128 |  | 0.607 |
| roadNet-CA | 16 | merge | 1.36 | 3.98 | 0.0371 |  | 0.0794 |  | 0.594 |
| roadNet-CA | 16 | merge+pk4 | 0.915 | 1.52 | 0.0716 |  | 0.0754 |  | 0.594 |
| roadNet-CA | 16 | mkl | 1.17 | 2.25 | 0.107 |  | 0.0751 |  | 0.522 |
| roadNet-CA | 16 | omp:dynamic:64 | 1.02 | 3.75 | 0.053 |  | 0.109 |  | 0.642 |
| roadNet-CA | 16 | omp:dynamic:64+pk4 | 0.745 | 1.64 | 0.0767 |  | 0.0857 |  | 0.623 |
| roadNet-CA | 16 | omp:static:0 | 1.31 | 3.74 | 0.0391 |  | 0.0792 |  | 0.593 |
| roadNet-CA | 16 | omp:static:0+pk1 | 1.37 | 3.57 | 0.0465 |  | 0.0808 |  | 0.591 |
| roadNet-CA | 16 | omp:static:0+pk2 | 0.905 | 1.25 | 0.0875 |  | 0.0751 |  | 0.53 |
| roadNet-CA | 16 | omp:static:0+pk4 | 0.928 | 1.72 | 0.065 |  | 0.0754 |  | 0.591 |
| roadNet-CA | 32 | merge | 1.09 | 3.3 | 0.0398 |  | 0.0749 |  | 0.595 |
| roadNet-CA | 32 | merge+pk4 | 0.775 | 1.12 | 0.0934 |  | 0.0709 |  | 0.6 |
| roadNet-CA | 32 | mkl | 0.97 | 1.7 | 0.134 |  | 0.072 |  | 0.511 |
| roadNet-CA | 32 | omp:dynamic:64 | 0.983 | 3.04 | 0.0503 |  | 0.091 |  | 0.643 |
| roadNet-CA | 32 | omp:dynamic:64+pk4 | 0.743 | 1.11 | 0.0963 |  | 0.0762 |  | 0.627 |
| roadNet-CA | 32 | omp:static:0 | 1.03 | 3.09 | 0.0407 |  | 0.0746 |  | 0.594 |
| roadNet-CA | 32 | omp:static:0+pk1 | 1.07 | 3.02 | 0.0484 |  | 0.0768 |  | 0.586 |
| roadNet-CA | 32 | omp:static:0+pk2 | 0.81 | 1.21 | 0.0923 |  | 0.0706 |  | 0.532 |
| roadNet-CA | 32 | omp:static:0+pk4 | 0.775 | 1.14 | 0.0891 |  | 0.071 |  | 0.599 |
| web-Google | 16 | merge | 0.947 | 1.69 | 0.143 |  | 0.153 |  | 1.62 |
| web-Google | 16 | merge+pk4 | 0.929 | 1.51 | 0.171 |  | 0.162 |  | 1.84 |
| web-Google | 16 | mkl | 1 | 1.69 | 0.278 |  | 0.145 |  | 0.995 |
| web-Google | 16 | omp:dynamic:64 | 0.711 | 1.56 | 0.152 |  | 0.16 |  | 1.68 |
| web-Google | 16 | omp:dynamic:64+pk4 | 0.877 | 1.62 | 0.165 |  | 0.168 |  | 1.92 |
| web-Google | 16 | omp:static:0 | 0.895 | 1.53 | 0.149 |  | 0.152 |  | 1.62 |
| web-Google | 16 | omp:static:0+pk1 | 0.996 | 1.6 | 0.181 |  | 0.169 |  | 1.57 |
| web-Google | 16 | omp:static:0+pk2 | 0.945 | 1.47 | 0.175 |  | 0.158 |  | 1.58 |
| web-Google | 16 | omp:static:0+pk4 | 0.937 | 1.63 | 0.164 |  | 0.166 |  | 1.82 |
| web-Google | 32 | merge | 0.744 | 1.3 | 0.137 |  | 0.117 |  | 1.64 |
| web-Google | 32 | merge+pk4 | 0.801 | 1.39 | 0.145 |  | 0.126 |  | 1.98 |
| web-Google | 32 | mkl | 0.832 | 1.36 | 0.264 |  | 0.115 |  | 0.994 |
| web-Google | 32 | omp:dynamic:64 | 0.661 | 1.23 | 0.139 |  | 0.121 |  | 1.69 |
| web-Google | 32 | omp:dynamic:64+pk4 | 0.781 | 1.35 | 0.146 |  | 0.128 |  | 1.97 |
| web-Google | 32 | omp:static:0 | 0.7 | 1.22 | 0.137 |  | 0.117 |  | 1.64 |
| web-Google | 32 | omp:static:0+pk1 | 0.806 | 1.38 | 0.149 |  | 0.128 |  | 1.69 |
| web-Google | 32 | omp:static:0+pk2 | 0.789 | 1.34 | 0.144 |  | 0.122 |  | 1.71 |
| web-Google | 32 | omp:static:0+pk4 | 0.797 | 1.39 | 0.142 |  | 0.127 |  | 1.92 |

## Each variant divided by MKL (same matrix, N)

| matrix | N | variant | cycles_vs_mkl | instructions_vs_mkl | ipc_vs_mkl | instr_per_nnzcol_vs_mkl | l1_miss_rate_vs_mkl | llc_miss_rate_vs_mkl | l1_miss_per_nnzcol_vs_mkl | llc_miss_per_nnzcol_vs_mkl | branch-misses_vs_mkl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cora | 16 | merge | 1.67 | 1.27 | 0.758 | 1.27 | 0.55 |  | 1.03 |  | 1.67 |
| cora | 16 | merge+pk4 | 1.55 | 1.06 | 0.684 | 1.06 | 0.666 |  | 1.09 |  | 1.06 |
| cora | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| cora | 16 | omp:dynamic:64 | 2.12 | 1.21 | 0.568 | 1.21 | 0.677 |  | 1.2 |  | 5.24 |
| cora | 16 | omp:dynamic:64+pk4 | 1.86 | 1.18 | 0.634 | 1.18 | 0.571 |  | 1.06 |  | 2.24 |
| cora | 16 | omp:static:0 | 1.53 | 1.16 | 0.756 | 1.16 | 0.614 |  | 1.03 |  | 1.19 |
| cora | 16 | omp:static:0+pk1 | 1.66 | 1.52 | 0.916 | 1.52 | 0.565 |  | 1.24 |  | 2.62 |
| cora | 16 | omp:static:0+pk2 | 1.6 | 0.946 | 0.592 | 0.946 | 0.697 |  | 1.02 |  | 1.62 |
| cora | 16 | omp:static:0+pk4 | 1.45 | 1.06 | 0.733 | 1.06 | 0.639 |  | 1.06 |  | 1.38 |
| cora | 32 | merge | 1.78 | 1.27 | 0.714 | 1.27 | 0.426 |  | 0.921 |  | 0.0991 |
| cora | 32 | merge+pk4 | 1.55 | 1.14 | 0.733 | 1.14 | 0.536 |  | 0.953 |  | 0.0666 |
| cora | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| cora | 32 | omp:dynamic:64 | 2.02 | 1.19 | 0.592 | 1.19 | 0.481 |  | 0.99 |  | 0.345 |
| cora | 32 | omp:dynamic:64+pk4 | 2.02 | 1.23 | 0.612 | 1.23 | 0.466 |  | 0.941 |  | 0.204 |
| cora | 32 | omp:static:0 | 1.73 | 1.19 | 0.692 | 1.19 | 0.452 |  | 0.918 |  | 0.0881 |
| cora | 32 | omp:static:0+pk1 | 1.95 | 1.7 | 0.873 | 1.7 | 0.405 |  | 1.07 |  | 1.08 |
| cora | 32 | omp:static:0+pk2 | 1.33 | 0.932 | 0.698 | 0.932 | 0.601 |  | 0.908 |  | 0.0544 |
| cora | 32 | omp:static:0+pk4 | 1.39 | 1.07 | 0.774 | 1.07 | 0.538 |  | 0.943 |  | 0.0692 |
| email-EuAll | 16 | merge | 1.94 | 1.35 | 0.696 | 1.35 | 0.394 |  | 1.01 |  | 27.5 |
| email-EuAll | 16 | merge+pk4 | 1.01 | 0.695 | 0.686 | 0.695 | 0.807 |  | 1.02 |  | 0.621 |
| email-EuAll | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| email-EuAll | 16 | omp:dynamic:64 | 4.42 | 1.14 | 0.259 | 1.14 | 0.427 |  | 1.18 |  | 74.5 |
| email-EuAll | 16 | omp:dynamic:64+pk4 | 2.45 | 0.845 | 0.344 | 0.845 | 0.513 |  | 1.11 |  | 91.8 |
| email-EuAll | 16 | omp:static:0 | 3.46 | 1.39 | 0.402 | 1.39 | 0.351 |  | 1.01 |  | 28.6 |
| email-EuAll | 16 | omp:static:0+pk1 | 2.84 | 1.09 | 0.384 | 1.09 | 0.552 |  | 1.04 |  | 3.8 |
| email-EuAll | 16 | omp:static:0+pk2 | 2.55 | 0.962 | 0.377 | 0.962 | 0.595 |  | 1.02 |  | 1.21 |
| email-EuAll | 16 | omp:static:0+pk4 | 3.07 | 1.19 | 0.387 | 1.19 | 0.469 |  | 1.03 |  | 1.37 |
| email-EuAll | 32 | merge | 1.67 | 1.35 | 0.804 | 1.35 | 0.354 |  | 0.963 |  | 15.5 |
| email-EuAll | 32 | merge+pk4 | 0.845 | 0.708 | 0.838 | 0.708 | 0.77 |  | 0.972 |  | 0.569 |
| email-EuAll | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| email-EuAll | 32 | omp:dynamic:64 | 2.94 | 1.2 | 0.407 | 1.2 | 0.382 |  | 1.04 |  | 30 |
| email-EuAll | 32 | omp:dynamic:64+pk4 | 1.75 | 0.717 | 0.409 | 0.717 | 0.604 |  | 1.01 |  | 38.4 |
| email-EuAll | 32 | omp:static:0 | 3.74 | 1.72 | 0.459 | 1.72 | 0.274 |  | 0.963 |  | 16.4 |
| email-EuAll | 32 | omp:static:0+pk1 | 3.12 | 1.22 | 0.39 | 1.22 | 0.451 |  | 0.988 |  | 1.49 |
| email-EuAll | 32 | omp:static:0+pk2 | 3.07 | 1.39 | 0.454 | 1.39 | 0.412 |  | 0.976 |  | 1.3 |
| email-EuAll | 32 | omp:static:0+pk4 | 3.03 | 1.27 | 0.418 | 1.27 | 0.421 |  | 0.973 |  | 1.28 |
| grid_d4_cov0 | 16 | merge | 1.26 | 0.98 | 0.775 | 0.98 | 0.589 |  | 0.996 |  | 0.188 |
| grid_d4_cov0 | 16 | merge+pk4 | 0.907 | 0.471 | 0.52 | 0.471 | 0.88 |  | 1 |  | 1.1 |
| grid_d4_cov0 | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov0 | 16 | omp:dynamic:64 | 2.31 | 0.859 | 0.372 | 0.859 | 0.733 |  | 1.07 |  | 7.37 |
| grid_d4_cov0 | 16 | omp:dynamic:64+pk4 | 1.14 | 0.528 | 0.464 | 0.528 | 0.896 |  | 1.02 |  | 2.33 |
| grid_d4_cov0 | 16 | omp:static:0 | 1.17 | 0.836 | 0.712 | 0.836 | 0.698 |  | 0.993 |  | 0.131 |
| grid_d4_cov0 | 16 | omp:static:0+pk1 | 1.86 | 1.63 | 0.875 | 1.63 | 0.549 |  | 1.47 |  | 1.17 |
| grid_d4_cov0 | 16 | omp:static:0+pk2 | 0.868 | 0.461 | 0.531 | 0.461 | 0.971 |  | 1 |  | 0.278 |
| grid_d4_cov0 | 16 | omp:static:0+pk4 | 0.924 | 0.532 | 0.575 | 0.532 | 0.852 |  | 0.998 |  | 1 |
| grid_d4_cov0 | 32 | merge | 1.38 | 0.964 | 0.7 | 0.964 | 0.483 |  | 0.952 |  | 0.116 |
| grid_d4_cov0 | 32 | merge+pk4 | 0.542 | 0.434 | 0.801 | 0.434 | 0.902 |  | 0.973 |  | 1.97 |
| grid_d4_cov0 | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov0 | 32 | omp:dynamic:64 | 1.36 | 0.895 | 0.66 | 0.895 | 0.533 |  | 0.993 |  | 3.6 |
| grid_d4_cov0 | 32 | omp:dynamic:64+pk4 | 0.582 | 0.455 | 0.783 | 0.455 | 0.855 |  | 0.992 |  | 2.44 |
| grid_d4_cov0 | 32 | omp:static:0 | 1.38 | 0.891 | 0.646 | 0.891 | 0.518 |  | 0.952 |  | 0.176 |
| grid_d4_cov0 | 32 | omp:static:0+pk1 | 1.42 | 1.82 | 1.28 | 1.82 | 0.412 |  | 1.27 |  | 0.607 |
| grid_d4_cov0 | 32 | omp:static:0+pk2 | 0.712 | 0.585 | 0.821 | 0.585 | 0.775 |  | 0.954 |  | 2.32 |
| grid_d4_cov0 | 32 | omp:static:0+pk4 | 0.578 | 0.465 | 0.805 | 0.465 | 0.828 |  | 0.976 |  | 2.1 |
| grid_d4_cov4 | 16 | merge | 1.58 | 1.05 | 0.665 | 1.05 | 0.482 |  | 1.05 |  | 22.8 |
| grid_d4_cov4 | 16 | merge+pk4 | 1.38 | 0.83 | 0.603 | 0.83 | 0.704 |  | 1.1 |  | 9.15 |
| grid_d4_cov4 | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov4 | 16 | omp:dynamic:64 | 2.53 | 0.952 | 0.377 | 0.952 | 0.394 |  | 1.1 |  | 47 |
| grid_d4_cov4 | 16 | omp:dynamic:64+pk4 | 1.97 | 0.887 | 0.449 | 0.887 | 0.539 |  | 1.13 |  | 51.4 |
| grid_d4_cov4 | 16 | omp:static:0 | 1.74 | 0.942 | 0.54 | 0.942 | 0.451 |  | 1.04 |  | 23.9 |
| grid_d4_cov4 | 16 | omp:static:0+pk1 | 1.28 | 0.832 | 0.65 | 0.832 | 0.721 |  | 1.14 |  | 15.8 |
| grid_d4_cov4 | 16 | omp:static:0+pk2 | 1.2 | 0.769 | 0.642 | 0.769 | 0.764 |  | 1.08 |  | 5.69 |
| grid_d4_cov4 | 16 | omp:static:0+pk4 | 1.49 | 0.907 | 0.61 | 0.907 | 0.611 |  | 1.12 |  | 17 |
| grid_d4_cov4 | 32 | merge | 1.02 | 1.06 | 1.04 | 1.06 | 0.442 |  | 0.999 |  | 15.1 |
| grid_d4_cov4 | 32 | merge+pk4 | 0.845 | 0.903 | 1.07 | 0.903 | 0.572 |  | 1.05 |  | 14.7 |
| grid_d4_cov4 | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| grid_d4_cov4 | 32 | omp:dynamic:64 | 1.24 | 0.984 | 0.795 | 0.984 | 0.431 |  | 1.04 |  | 26.3 |
| grid_d4_cov4 | 32 | omp:dynamic:64+pk4 | 0.945 | 0.875 | 0.926 | 0.875 | 0.525 |  | 1.07 |  | 30.2 |
| grid_d4_cov4 | 32 | omp:static:0 | 1.03 | 0.986 | 0.958 | 0.986 | 0.438 |  | 0.999 |  | 15 |
| grid_d4_cov4 | 32 | omp:static:0+pk1 | 0.843 | 0.853 | 1.01 | 0.853 | 0.616 |  | 1.07 |  | 12.4 |
| grid_d4_cov4 | 32 | omp:static:0+pk2 | 0.874 | 0.92 | 1.05 | 0.92 | 0.56 |  | 1.04 |  | 13 |
| grid_d4_cov4 | 32 | omp:static:0+pk4 | 0.84 | 0.89 | 1.06 | 0.89 | 0.558 |  | 1.05 |  | 13.9 |
| roadNet-CA | 16 | merge | 1.52 | 1.77 | 1.17 | 1.77 | 0.346 |  | 1.06 |  | 1.14 |
| roadNet-CA | 16 | merge+pk4 | 0.866 | 0.678 | 0.783 | 0.678 | 0.668 |  | 1 |  | 1.14 |
| roadNet-CA | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| roadNet-CA | 16 | omp:dynamic:64 | 1.9 | 1.67 | 0.876 | 1.67 | 0.494 |  | 1.45 |  | 1.23 |
| roadNet-CA | 16 | omp:dynamic:64+pk4 | 1.14 | 0.73 | 0.637 | 0.73 | 0.716 |  | 1.14 |  | 1.19 |
| roadNet-CA | 16 | omp:static:0 | 1.48 | 1.66 | 1.12 | 1.66 | 0.365 |  | 1.06 |  | 1.14 |
| roadNet-CA | 16 | omp:static:0+pk1 | 1.36 | 1.59 | 1.17 | 1.59 | 0.434 |  | 1.08 |  | 1.13 |
| roadNet-CA | 16 | omp:static:0+pk2 | 0.717 | 0.555 | 0.774 | 0.555 | 0.817 |  | 1 |  | 1.02 |
| roadNet-CA | 16 | omp:static:0+pk4 | 0.965 | 0.767 | 0.794 | 0.767 | 0.606 |  | 1 |  | 1.13 |
| roadNet-CA | 32 | merge | 1.74 | 1.95 | 1.12 | 1.95 | 0.297 |  | 1.04 |  | 1.16 |
| roadNet-CA | 32 | merge+pk4 | 0.828 | 0.662 | 0.799 | 0.662 | 0.697 |  | 0.984 |  | 1.17 |
| roadNet-CA | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| roadNet-CA | 32 | omp:dynamic:64 | 1.77 | 1.79 | 1.01 | 1.79 | 0.375 |  | 1.26 |  | 1.26 |
| roadNet-CA | 32 | omp:dynamic:64+pk4 | 0.855 | 0.655 | 0.766 | 0.655 | 0.719 |  | 1.06 |  | 1.23 |
| roadNet-CA | 32 | omp:static:0 | 1.72 | 1.82 | 1.06 | 1.82 | 0.304 |  | 1.04 |  | 1.16 |
| roadNet-CA | 32 | omp:static:0+pk1 | 1.61 | 1.78 | 1.1 | 1.78 | 0.361 |  | 1.07 |  | 1.15 |
| roadNet-CA | 32 | omp:static:0+pk2 | 0.855 | 0.714 | 0.836 | 0.714 | 0.689 |  | 0.981 |  | 1.04 |
| roadNet-CA | 32 | omp:static:0+pk4 | 0.838 | 0.67 | 0.799 | 0.67 | 0.665 |  | 0.985 |  | 1.17 |
| web-Google | 16 | merge | 1.06 | 1 | 0.944 | 1 | 0.513 |  | 1.06 |  | 1.63 |
| web-Google | 16 | merge+pk4 | 0.964 | 0.893 | 0.926 | 0.893 | 0.617 |  | 1.12 |  | 1.85 |
| web-Google | 16 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| web-Google | 16 | omp:dynamic:64 | 1.3 | 0.924 | 0.709 | 0.924 | 0.549 |  | 1.11 |  | 1.69 |
| web-Google | 16 | omp:dynamic:64+pk4 | 1.1 | 0.963 | 0.874 | 0.963 | 0.595 |  | 1.16 |  | 1.93 |
| web-Google | 16 | omp:static:0 | 1.02 | 0.908 | 0.892 | 0.908 | 0.538 |  | 1.05 |  | 1.63 |
| web-Google | 16 | omp:static:0+pk1 | 0.958 | 0.951 | 0.993 | 0.951 | 0.651 |  | 1.17 |  | 1.58 |
| web-Google | 16 | omp:static:0+pk2 | 0.923 | 0.869 | 0.942 | 0.869 | 0.629 |  | 1.09 |  | 1.59 |
| web-Google | 16 | omp:static:0+pk4 | 1.03 | 0.966 | 0.934 | 0.966 | 0.589 |  | 1.15 |  | 1.83 |
| web-Google | 32 | merge | 1.07 | 0.957 | 0.895 | 0.957 | 0.52 |  | 1.02 |  | 1.65 |
| web-Google | 32 | merge+pk4 | 1.06 | 1.02 | 0.963 | 1.02 | 0.549 |  | 1.09 |  | 1.99 |
| web-Google | 32 | mkl | 1 | 1 | 1 | 1 | 1 |  | 1 |  | 1 |
| web-Google | 32 | omp:dynamic:64 | 1.14 | 0.902 | 0.795 | 0.902 | 0.528 |  | 1.05 |  | 1.7 |
| web-Google | 32 | omp:dynamic:64+pk4 | 1.06 | 0.994 | 0.939 | 0.994 | 0.553 |  | 1.11 |  | 1.98 |
| web-Google | 32 | omp:static:0 | 1.06 | 0.892 | 0.842 | 0.892 | 0.52 |  | 1.02 |  | 1.65 |
| web-Google | 32 | omp:static:0+pk1 | 1.05 | 1.02 | 0.97 | 1.02 | 0.563 |  | 1.11 |  | 1.7 |
| web-Google | 32 | omp:static:0+pk2 | 1.03 | 0.981 | 0.949 | 0.981 | 0.546 |  | 1.06 |  | 1.72 |
| web-Google | 32 | omp:static:0+pk4 | 1.06 | 1.02 | 0.958 | 1.02 | 0.539 |  | 1.1 |  | 1.93 |

## Interpretation

Rules (vs MKL on the same matrix and N): instructions per nonzero-column > 1.5x -> code generation; LLC misses per nonzero-column > 1.25x -> B access locality; IPC < 1.5 with L1 miss rate < 0.1 and LLC misses per nonzero-column < 0.02 -> latency chain. Thresholds are constants at the top of cpu_perf.py.

- cora, N=16, merge: none of the three rules fires
- cora, N=16, merge+pk4: none of the three rules fires
- cora, N=16, mkl: none of the three rules fires
- cora, N=16, omp:dynamic:64: none of the three rules fires
- cora, N=16, omp:dynamic:64+pk4: none of the three rules fires
- cora, N=16, omp:static:0: none of the three rules fires
- cora, N=16, omp:static:0+pk1: code generation (1.52x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- cora, N=16, omp:static:0+pk2: none of the three rules fires
- cora, N=16, omp:static:0+pk4: none of the three rules fires
- cora, N=32, merge: none of the three rules fires
- cora, N=32, merge+pk4: none of the three rules fires
- cora, N=32, mkl: none of the three rules fires
- cora, N=32, omp:dynamic:64: none of the three rules fires
- cora, N=32, omp:dynamic:64+pk4: none of the three rules fires
- cora, N=32, omp:static:0: none of the three rules fires
- cora, N=32, omp:static:0+pk1: code generation (1.70x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- cora, N=32, omp:static:0+pk2: none of the three rules fires
- cora, N=32, omp:static:0+pk4: none of the three rules fires
- email-EuAll, N=16, merge: none of the three rules fires
- email-EuAll, N=16, merge+pk4: none of the three rules fires
- email-EuAll, N=16, mkl: none of the three rules fires
- email-EuAll, N=16, omp:dynamic:64: none of the three rules fires
- email-EuAll, N=16, omp:dynamic:64+pk4: none of the three rules fires
- email-EuAll, N=16, omp:static:0: none of the three rules fires
- email-EuAll, N=16, omp:static:0+pk1: none of the three rules fires
- email-EuAll, N=16, omp:static:0+pk2: none of the three rules fires
- email-EuAll, N=16, omp:static:0+pk4: none of the three rules fires
- email-EuAll, N=32, merge: none of the three rules fires
- email-EuAll, N=32, merge+pk4: none of the three rules fires
- email-EuAll, N=32, mkl: none of the three rules fires
- email-EuAll, N=32, omp:dynamic:64: none of the three rules fires
- email-EuAll, N=32, omp:dynamic:64+pk4: none of the three rules fires
- email-EuAll, N=32, omp:static:0: code generation (1.72x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- email-EuAll, N=32, omp:static:0+pk1: none of the three rules fires
- email-EuAll, N=32, omp:static:0+pk2: none of the three rules fires
- email-EuAll, N=32, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov0, N=16, merge: none of the three rules fires
- grid_d4_cov0, N=16, merge+pk4: none of the three rules fires
- grid_d4_cov0, N=16, mkl: none of the three rules fires
- grid_d4_cov0, N=16, omp:dynamic:64: none of the three rules fires
- grid_d4_cov0, N=16, omp:dynamic:64+pk4: none of the three rules fires
- grid_d4_cov0, N=16, omp:static:0: none of the three rules fires
- grid_d4_cov0, N=16, omp:static:0+pk1: code generation (1.63x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- grid_d4_cov0, N=16, omp:static:0+pk2: none of the three rules fires
- grid_d4_cov0, N=16, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov0, N=32, merge: none of the three rules fires
- grid_d4_cov0, N=32, merge+pk4: none of the three rules fires
- grid_d4_cov0, N=32, mkl: none of the three rules fires
- grid_d4_cov0, N=32, omp:dynamic:64: none of the three rules fires
- grid_d4_cov0, N=32, omp:dynamic:64+pk4: none of the three rules fires
- grid_d4_cov0, N=32, omp:static:0: none of the three rules fires
- grid_d4_cov0, N=32, omp:static:0+pk1: code generation (1.82x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- grid_d4_cov0, N=32, omp:static:0+pk2: none of the three rules fires
- grid_d4_cov0, N=32, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov4, N=16, merge: none of the three rules fires
- grid_d4_cov4, N=16, merge+pk4: none of the three rules fires
- grid_d4_cov4, N=16, mkl: none of the three rules fires
- grid_d4_cov4, N=16, omp:dynamic:64: none of the three rules fires
- grid_d4_cov4, N=16, omp:dynamic:64+pk4: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0+pk1: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0+pk2: none of the three rules fires
- grid_d4_cov4, N=16, omp:static:0+pk4: none of the three rules fires
- grid_d4_cov4, N=32, merge: none of the three rules fires
- grid_d4_cov4, N=32, merge+pk4: none of the three rules fires
- grid_d4_cov4, N=32, mkl: none of the three rules fires
- grid_d4_cov4, N=32, omp:dynamic:64: none of the three rules fires
- grid_d4_cov4, N=32, omp:dynamic:64+pk4: none of the three rules fires
- grid_d4_cov4, N=32, omp:static:0: none of the three rules fires
- grid_d4_cov4, N=32, omp:static:0+pk1: none of the three rules fires
- grid_d4_cov4, N=32, omp:static:0+pk2: none of the three rules fires
- grid_d4_cov4, N=32, omp:static:0+pk4: none of the three rules fires
- roadNet-CA, N=16, merge: code generation (1.77x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, merge+pk4: none of the three rules fires
- roadNet-CA, N=16, mkl: none of the three rules fires
- roadNet-CA, N=16, omp:dynamic:64: code generation (1.67x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, omp:dynamic:64+pk4: none of the three rules fires
- roadNet-CA, N=16, omp:static:0: code generation (1.66x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, omp:static:0+pk1: code generation (1.59x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=16, omp:static:0+pk2: none of the three rules fires
- roadNet-CA, N=16, omp:static:0+pk4: none of the three rules fires
- roadNet-CA, N=32, merge: code generation (1.95x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=32, merge+pk4: none of the three rules fires
- roadNet-CA, N=32, mkl: none of the three rules fires
- roadNet-CA, N=32, omp:dynamic:64: code generation (1.79x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=32, omp:dynamic:64+pk4: none of the three rules fires
- roadNet-CA, N=32, omp:static:0: code generation (1.82x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=32, omp:static:0+pk1: code generation (1.78x MKL instructions per nonzero-column; check objdump of row_tile<16>)
- roadNet-CA, N=32, omp:static:0+pk2: none of the three rules fires
- roadNet-CA, N=32, omp:static:0+pk4: none of the three rules fires
- web-Google, N=16, merge: none of the three rules fires
- web-Google, N=16, merge+pk4: none of the three rules fires
- web-Google, N=16, mkl: none of the three rules fires
- web-Google, N=16, omp:dynamic:64: none of the three rules fires
- web-Google, N=16, omp:dynamic:64+pk4: none of the three rules fires
- web-Google, N=16, omp:static:0: none of the three rules fires
- web-Google, N=16, omp:static:0+pk1: none of the three rules fires
- web-Google, N=16, omp:static:0+pk2: none of the three rules fires
- web-Google, N=16, omp:static:0+pk4: none of the three rules fires
- web-Google, N=32, merge: none of the three rules fires
- web-Google, N=32, merge+pk4: none of the three rules fires
- web-Google, N=32, mkl: none of the three rules fires
- web-Google, N=32, omp:dynamic:64: none of the three rules fires
- web-Google, N=32, omp:dynamic:64+pk4: none of the three rules fires
- web-Google, N=32, omp:static:0: none of the three rules fires
- web-Google, N=32, omp:static:0+pk1: none of the three rules fires
- web-Google, N=32, omp:static:0+pk2: none of the three rules fires
- web-Google, N=32, omp:static:0+pk4: none of the three rules fires

## Geomean time (ms) over matrices, per N

| variant | 16 | 32 | 64 |
|---|---|---|---|
| merge | 0.305 | 0.737 | 1.16 |
| merge+pk4 | 0.234 | 0.523 | 1.14 |
| mkl | 0.199 | 0.526 | 1.36 |
| omp:dynamic:64 | 0.455 | 0.898 | 1.32 |
| omp:dynamic:64+pk4 | 0.331 | 0.651 | 1.3 |
| omp:static:0 | 0.323 | 0.817 | 1.25 |
| omp:static:0+pk1 | 0.319 | 0.783 | 1.26 |
| omp:static:0+pk2 | 0.258 | 0.635 | 1.26 |
| omp:static:0+pk4 | 0.28 | 0.63 | 1.26 |

## Ratios of geomean times (below 1 = the numerator is faster)

| ablation | 16 | 32 | 64 |
|---|---|---|---|
| merge+pk4 / merge | 0.766 | 0.709 | 0.989 |
| omp:dynamic:64+pk4 / omp:dynamic:64 | 0.727 | 0.725 | 0.982 |
| omp:static:0+pk1 / omp:static:0 | 0.986 | 0.958 | 1.01 |
| omp:static:0+pk2 / omp:static:0 | 0.799 | 0.777 | 1.01 |
| omp:static:0+pk4 / omp:static:0 | 0.864 | 0.772 | 1.01 |
| merge / mkl | 1.53 | 1.4 | 0.851 |
| merge+pk4 / mkl | 1.17 | 0.994 | 0.841 |
| omp:dynamic:64 / mkl | 2.28 | 1.71 | 0.971 |
| omp:dynamic:64+pk4 / mkl | 1.66 | 1.24 | 0.953 |
| omp:static:0 / mkl | 1.62 | 1.55 | 0.917 |
| omp:static:0+pk1 / mkl | 1.6 | 1.49 | 0.927 |
| omp:static:0+pk2 / mkl | 1.3 | 1.21 | 0.93 |
| omp:static:0+pk4 / mkl | 1.4 | 1.2 | 0.93 |

## Keep rule for `+pk<R>` (N = 16, 32; ratio = variant / base time per matrix)

| variant | N | matrices | geomean ratio | worst ratio | faster on all | keep rule |
|---|---|---|---|---|---|---|
| merge+pk4 | 16 | 6 | 0.766 | 0.96 | True | True |
| merge+pk4 | 32 | 6 | 0.709 | 1.02 | False | False |
| omp:dynamic:64+pk4 | 16 | 6 | 0.727 | 0.91 | True | True |
| omp:dynamic:64+pk4 | 32 | 6 | 0.725 | 1.02 | False | True |
| omp:static:0+pk1 | 16 | 6 | 0.986 | 1.48 | False | False |
| omp:static:0+pk1 | 32 | 6 | 0.958 | 1.1 | False | False |
| omp:static:0+pk2 | 16 | 6 | 0.799 | 1.1 | False | False |
| omp:static:0+pk2 | 32 | 6 | 0.777 | 1 | False | True |
| omp:static:0+pk4 | 16 | 6 | 0.864 | 1.04 | False | False |
| omp:static:0+pk4 | 32 | 6 | 0.772 | 1.03 | False | False |

## Per-matrix times (ms)

| matrix | variant | 16 | 32 | 64 |
|---|---|---|---|---|
| cora | merge | 0.00496 | 0.00782 | 0.00849 |
| cora | merge+pk4 | 0.00476 | 0.00651 | 0.0085 |
| cora | mkl | 0.00297 | 0.00426 | 0.00675 |
| cora | omp:dynamic:64 | 0.0064 | 0.00863 | 0.0095 |
| cora | omp:dynamic:64+pk4 | 0.00583 | 0.00876 | 0.00935 |
| cora | omp:static:0 | 0.00403 | 0.00703 | 0.0078 |
| cora | omp:static:0+pk1 | 0.0048 | 0.00776 | 0.00792 |
| cora | omp:static:0+pk2 | 0.00446 | 0.00537 | 0.00795 |
| cora | omp:static:0+pk4 | 0.00421 | 0.00588 | 0.00795 |
| email-EuAll | merge | 0.156 | 0.29 | 0.661 |
| email-EuAll | merge+pk4 | 0.081 | 0.156 | 0.618 |
| email-EuAll | mkl | 0.0782 | 0.162 | 0.92 |
| email-EuAll | omp:dynamic:64 | 0.309 | 0.489 | 0.946 |
| email-EuAll | omp:dynamic:64+pk4 | 0.194 | 0.312 | 0.861 |
| email-EuAll | omp:static:0 | 0.254 | 0.599 | 1.15 |
| email-EuAll | omp:static:0+pk1 | 0.196 | 0.496 | 1.18 |
| email-EuAll | omp:static:0+pk2 | 0.199 | 0.497 | 1.2 |
| email-EuAll | omp:static:0+pk4 | 0.218 | 0.495 | 1.2 |
| grid_d4_cov0 | merge | 0.24 | 1.3 | 2.12 |
| grid_d4_cov0 | merge+pk4 | 0.179 | 0.669 | 2.12 |
| grid_d4_cov0 | mkl | 0.182 | 0.973 | 2.88 |
| grid_d4_cov0 | omp:dynamic:64 | 0.417 | 1.54 | 2.31 |
| grid_d4_cov0 | omp:dynamic:64+pk4 | 0.239 | 0.771 | 2.31 |
| grid_d4_cov0 | omp:static:0 | 0.248 | 1.3 | 2.12 |
| grid_d4_cov0 | omp:static:0+pk1 | 0.367 | 1.42 | 2.14 |
| grid_d4_cov0 | omp:static:0+pk2 | 0.18 | 0.798 | 2.14 |
| grid_d4_cov0 | omp:static:0+pk4 | 0.186 | 0.692 | 2.14 |
| grid_d4_cov4 | merge | 0.317 | 1.05 | 1.95 |
| grid_d4_cov4 | merge+pk4 | 0.287 | 0.909 | 1.95 |
| grid_d4_cov4 | mkl | 0.185 | 0.96 | 2.55 |
| grid_d4_cov4 | omp:dynamic:64 | 0.493 | 1.27 | 2.18 |
| grid_d4_cov4 | omp:dynamic:64+pk4 | 0.404 | 0.996 | 2.18 |
| grid_d4_cov4 | omp:static:0 | 0.348 | 1.05 | 1.95 |
| grid_d4_cov4 | omp:static:0+pk1 | 0.275 | 0.886 | 1.97 |
| grid_d4_cov4 | omp:static:0+pk2 | 0.268 | 0.934 | 1.97 |
| grid_d4_cov4 | omp:static:0+pk4 | 0.305 | 0.918 | 1.97 |
| roadNet-CA | merge | 4.78 | 9.37 | 12.7 |
| roadNet-CA | merge+pk4 | 3.04 | 5.89 | 12.7 |
| roadNet-CA | mkl | 3.26 | 6.3 | 12.3 |
| roadNet-CA | omp:dynamic:64 | 6.5 | 10.7 | 13.6 |
| roadNet-CA | omp:dynamic:64+pk4 | 3.98 | 6.29 | 13.6 |
| roadNet-CA | omp:static:0 | 4.59 | 9.3 | 12.6 |
| roadNet-CA | omp:static:0+pk1 | 4.08 | 8.44 | 12.5 |
| roadNet-CA | omp:static:0+pk2 | 2.73 | 5.94 | 12.5 |
| roadNet-CA | omp:static:0+pk4 | 3.19 | 5.98 | 12.5 |
| web-Google | merge | 2.86 | 5.53 | 8.17 |
| web-Google | merge+pk4 | 2.7 | 5.65 | 8.15 |
| web-Google | mkl | 2.46 | 5.24 | 11.3 |
| web-Google | omp:dynamic:64 | 3.36 | 5.97 | 8.61 |
| web-Google | omp:dynamic:64+pk4 | 3.02 | 5.74 | 8.61 |
| web-Google | omp:static:0 | 2.83 | 5.52 | 8.13 |
| web-Google | omp:static:0+pk1 | 2.71 | 5.62 | 8.14 |
| web-Google | omp:static:0+pk2 | 2.55 | 5.53 | 8.15 |
| web-Google | omp:static:0+pk4 | 2.86 | 5.66 | 8.15 |
