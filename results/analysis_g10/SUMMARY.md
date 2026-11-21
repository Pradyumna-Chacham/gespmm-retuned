# G10: column-major cuSPARSE (RTX 5060 Ti, warm, same run)

118 matrices, 701 cells. W = column-major faster beyond the same-run tie band.

## Status counts

| variant               |   ok |   oom |
|:----------------------|-----:|------:|
| cusparse_col_csr_alg1 |  701 |     7 |
| cusparse_col_csr_alg2 |  701 |     7 |
| cusparse_col_csr_alg3 |  701 |     7 |
| cusparse_col_default  |  701 |     7 |
| cusparse_csr_alg1     |  706 |     2 |
| cusparse_csr_alg2     |  706 |     2 |
| cusparse_csr_alg3     |  706 |     2 |
| cusparse_default      |  706 |     2 |

## Overall

| group | cells | col ÷ row (geomean) | col W/T/L | gain | cells gain > 1% | max gain | auto ÷ cuSPARSE → with col |
|---|---|---|---|---|---|---|---|
| all | 701 | 4.166 | 5/1/695 | 1.0007 | 0.7% | 1.189 | 1.256 → 1.255 |
| real graphs | 395 | 4.235 | 5/1/389 | 1.0013 | 1.3% | 1.189 | 1.115 → 1.114 |

## By N

| group | cells | col ÷ row (geomean) | col W/T/L | gain | cells gain > 1% | max gain | auto ÷ cuSPARSE → with col |
|---|---|---|---|---|---|---|---|
| N=16 | 118 | 3.221 | 5/1/112 | 1.0044 | 4.2% | 1.189 | 1.343 → 1.337 |
| N=32 | 118 | 4.756 | 0/0/118 | 1.0000 | 0.0% | 1.000 | 1.114 → 1.114 |
| N=64 | 118 | 4.654 | 0/0/118 | 1.0000 | 0.0% | 1.000 | 1.167 → 1.167 |
| N=128 | 118 | 4.433 | 0/0/118 | 1.0000 | 0.0% | 1.000 | 1.249 → 1.249 |
| N=256 | 116 | 4.175 | 0/0/116 | 1.0000 | 0.0% | 1.000 | 1.292 → 1.292 |
| N=512 | 113 | 3.954 | 0/0/113 | 1.0000 | 0.0% | 1.000 | 1.402 → 1.402 |

## By family

| group | cells | col ÷ row (geomean) | col W/T/L | gain | cells gain > 1% | max gain | auto ÷ cuSPARSE → with col |
|---|---|---|---|---|---|---|---|
| gnn | 18 | 3.281 | 1/0/17 | 1.0021 | 5.6% | 1.039 | 1.189 → 1.187 |
| grid | 252 | 3.605 | 0/0/252 | 1.0000 | 0.0% | 1.000 | 1.518 → 1.518 |
| paper_er | 18 | 6.171 | 0/0/18 | 1.0000 | 0.0% | 1.000 | 1.479 → 1.479 |
| rmat | 18 | 6.241 | 0/0/18 | 1.0000 | 0.0% | 1.000 | 1.191 → 1.191 |
| size | 18 | 9.917 | 0/0/18 | 1.0000 | 0.0% | 1.000 | 1.083 → 1.083 |
| snap | 377 | 4.287 | 4/1/372 | 1.0013 | 1.1% | 1.189 | 1.112 → 1.111 |

## Winning algorithm

row-major: cusparse_csr_alg3 379, cusparse_csr_alg2 174, cusparse_default 135, cusparse_csr_alg1 13

column-major: cusparse_col_default 357, cusparse_col_csr_alg1 323, cusparse_col_csr_alg3 20, cusparse_col_csr_alg2 1

## Transpose cost (one B transpose ÷ column-major SpMM time)

geomean 0.150, median 0.181; cells where col wins even before the transpose: 5, and after adding it: 0

## Cells where column-major wins

| matrix                 | family   |   N |      row |      col |   gain | col_alg               |   xpose |
|:-----------------------|:---------|----:|---------:|---------:|-------:|:----------------------|--------:|
| email-Eu-core          | snap     |  16 | 0.008896 | 0.007482 |  1.189 | cusparse_col_default  |  3.871  |
| soc-sign-bitcoin-alpha | snap     |  16 | 0.01089  | 0.009591 |  1.136 | cusparse_col_csr_alg1 |  0.694  |
| email-Eu-core-temporal | snap     |  16 | 0.008086 | 0.007379 |  1.096 | cusparse_col_default  |  3.777  |
| web-NotreDame          | snap     |  16 | 0.2402   | 0.2193   |  1.095 | cusparse_col_csr_alg1 |  0.4107 |
| cora                   | gnn      |  16 | 0.008505 | 0.008189 |  1.039 | cusparse_col_default  |  3.212  |
