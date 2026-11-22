# G11: ours (auto) against dgSPARSE and Sputnik (RTX 5060 Ti, warm, same run)

118 matrices, 352 cells (N = 32, 128, 512). Ratios are baseline ÷ auto (> 1: ours faster), geomean; W = ours faster beyond the same-run tie band.

## Overall

| group | cells | vs cuSPARSE | vs dgSPARSE (best of 7) | dg W/T/L | dg cells | vs Sputnik | sp W/T/L | sp cells | vs best GPU baseline | best W/T/L |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 352 | 1.243 | 1.319 | 283/17/52 | 352 | 1.284 | 248/21/72 | 341 | 1.099 | 208/28/116 |
| real graphs | 199 | 1.099 | 1.253 | 159/11/29 | 199 | 1.210 | 128/12/48 | 188 | 1.020 | 99/17/83 |

## By N

| group | cells | vs cuSPARSE | vs dgSPARSE (best of 7) | dg W/T/L | dg cells | vs Sputnik | sp W/T/L | sp cells | vs best GPU baseline | best W/T/L |
|---|---|---|---|---|---|---|---|---|---|---|
| N=32 | 118 | 1.096 | 1.460 | 100/3/15 | 118 | 1.329 | 80/2/36 | 118 | 1.012 | 67/4/47 |
| N=128 | 118 | 1.298 | 1.233 | 94/8/16 | 118 | 1.301 | 93/9/15 | 117 | 1.149 | 73/13/32 |
| N=512 | 116 | 1.351 | 1.273 | 89/6/21 | 116 | 1.217 | 75/10/21 | 106 | 1.144 | 68/11/37 |

## By family

| group | cells | vs cuSPARSE | vs dgSPARSE (best of 7) | dg W/T/L | dg cells | vs Sputnik | sp W/T/L | sp cells | vs best GPU baseline | best W/T/L |
|---|---|---|---|---|---|---|---|---|---|---|
| gnn | 9 | 1.241 | 1.268 | 8/0/1 | 9 | 1.083 | 5/1/3 | 9 | 1.017 | 4/1/4 |
| grid | 126 | 1.510 | 1.431 | 104/1/21 | 126 | 1.431 | 100/8/18 | 126 | 1.238 | 93/6/27 |
| paper_er | 9 | 1.465 | 1.386 | 8/0/1 | 9 | 1.273 | 8/0/1 | 9 | 1.232 | 8/0/1 |
| rmat | 9 | 1.131 | 1.430 | 6/2/1 | 9 | 1.218 | 6/1/2 | 9 | 1.104 | 5/2/2 |
| size | 9 | 1.150 | 1.129 | 6/3/0 | 9 | 1.013 | 6/0/3 | 9 | 0.982 | 3/3/3 |
| snap | 190 | 1.092 | 1.252 | 151/11/28 | 190 | 1.217 | 123/11/45 | 179 | 1.020 | 95/16/79 |

## Fastest GPU baseline per cell

Sputnik 141, cuSPARSE 113, dgSPARSE 98

## dgSPARSE's winning algorithm

dgsparse_seq_row 99, dgsparse_rc_nnz 74, dgsparse_rc_row 64, dgsparse_default 61, dgsparse_par_row 31, dgsparse_seq_nnz 23

## Sputnik row swizzle (preprocess) ÷ one Sputnik SpMM

geomean 3.73, median 4.22 (host sort + upload, once per matrix; not in the ratios above)

## Variant status (expected cells per variant: matrices × N; a crash leaves no row)

| proc   | variant           |   ok |   wrong |   other |   crashed |
|:-------|:------------------|-----:|--------:|--------:|----------:|
| G11    | auto              |  352 |       0 |       2 |         0 |
| G11    | cusparse_csr_alg1 |  352 |       0 |       2 |         0 |
| G11    | cusparse_csr_alg2 |  352 |       0 |       2 |         0 |
| G11    | cusparse_csr_alg3 |  352 |       0 |       2 |         0 |
| G11    | cusparse_default  |  352 |       0 |       2 |         0 |
| G11    | dgsparse_default  |  352 |       0 |       2 |         0 |
| G11    | dgsparse_par_row  |  352 |       0 |       2 |         0 |
| G11    | dgsparse_rc_row   |  352 |       0 |       2 |         0 |
| G11    | dgsparse_seq_row  |  352 |       0 |       2 |         0 |
| G11    | sputnik           |  341 |       8 |       2 |         3 |
| G11nnz | auto              |  340 |       0 |       2 |        12 |
| G11nnz | cusparse_csr_alg1 |  352 |       0 |       2 |         0 |
| G11nnz | cusparse_csr_alg2 |  352 |       0 |       2 |         0 |
| G11nnz | cusparse_csr_alg3 |  352 |       0 |       2 |         0 |
| G11nnz | cusparse_default  |  352 |       0 |       2 |         0 |
| G11nnz | dgsparse_par_nnz  |  340 |       0 |      14 |         0 |
| G11nnz | dgsparse_rc_nnz   |  340 |       0 |       2 |        12 |
| G11nnz | dgsparse_seq_nnz  |  352 |       0 |       2 |         0 |

## Sputnik cells that are not ok

| matrix             |   N | sp_status   |         KN |
|:-------------------|----:|:------------|-----------:|
| as-Skitter         | 512 | wrong       |  868564480 |
| cit-Patents        | 512 | crashed     | 1932681216 |
| com-Youtube        | 512 | wrong       |  581063680 |
| roadNet-CA         | 512 | wrong       | 1009295872 |
| roadNet-PA         | 512 | wrong       |  558551040 |
| roadNet-TX         | 512 | wrong       |  713412096 |
| soc-LiveJournal1   | 128 | wrong       |  620489088 |
| sx-stackoverflow   | 512 | crashed     | 1332212224 |
| wiki-Talk          | 512 | crashed     | 1225925120 |
| wiki-talk-temporal | 512 | wrong       |  583756288 |
| wiki-topcats       | 512 | wrong       |  917242368 |

## Cells where auto loses to the best GPU baseline beyond the tie band

| matrix                  | family   |   N |   vs_cus |   vs_dg | dg_alg           |   vs_sp | best_ext   |
|:------------------------|:---------|----:|---------:|--------:|:-----------------|--------:|:-----------|
| wiki-RfA                | snap     |  32 |    0.443 |   1.384 | dgsparse_seq_nnz |   0.844 | cuSPARSE   |
| grid_d128_cov2          | grid     |  32 |    0.818 |   0.750 | dgsparse_par_row |   0.507 | Sputnik    |
| cit-HepTh               | snap     |  32 |    0.540 |   1.153 | dgsparse_seq_row |   0.550 | cuSPARSE   |
| ca-HepPh                | snap     |  32 |    0.543 |   1.225 | dgsparse_seq_row |   0.617 | cuSPARSE   |
| grid_d64_cov2           | grid     |  32 |    0.727 |   0.952 | dgsparse_seq_row |   0.552 | Sputnik    |
| ca-GrQc                 | snap     |  32 |    0.756 |   0.976 | dgsparse_seq_row |   0.629 | Sputnik    |
| cit-HepPh               | snap     |  32 |    0.658 |   0.846 | dgsparse_seq_row |   0.634 | Sputnik    |
| ca-CondMat              | snap     |  32 |    0.822 |   1.104 | dgsparse_seq_row |   0.635 | Sputnik    |
| ca-AstroPh              | snap     |  32 |    0.678 |   1.064 | dgsparse_seq_row |   0.714 | cuSPARSE   |
| p2p-Gnutella06          | snap     |  32 |    1.006 |   1.143 | dgsparse_seq_row |   0.683 | Sputnik    |
| size_m14_d16_cov1       | size     |  32 |    0.825 |   1.157 | dgsparse_seq_row |   0.703 | Sputnik    |
| pubmed                  | gnn      |  32 |    0.913 |   1.131 | dgsparse_seq_row |   0.703 | Sputnik    |
| grid_d32_cov0           | grid     |  32 |    0.718 |   0.772 | dgsparse_seq_row |   1.020 | cuSPARSE   |
| soc-sign-bitcoin-alpha  | snap     | 128 |    0.721 |   0.765 | dgsparse_rc_nnz  |   0.968 | cuSPARSE   |
| soc-Slashdot0902        | snap     |  32 |    0.732 |   1.372 | dgsparse_seq_row |   0.949 | cuSPARSE   |
| soc-sign-bitcoin-alpha  | snap     | 512 |    0.755 |   0.790 | dgsparse_rc_nnz  |   1.051 | cuSPARSE   |
| rmat_m18_d64            | rmat     | 512 |    0.888 |   0.868 | dgsparse_rc_nnz  |   0.760 | Sputnik    |
| ca-HepTh                | snap     |  32 |    0.933 |   1.210 | dgsparse_seq_row |   0.760 | Sputnik    |
| grid_d128_cov16         | grid     | 512 |    1.287 |   0.761 | dgsparse_par_row |   0.852 | dgSPARSE   |
| grid_d128_cov4          | grid     | 128 |    1.287 |   0.761 | dgsparse_par_row |   0.819 | dgSPARSE   |
| grid_d128_cov4          | grid     | 512 |    1.287 |   0.765 | dgsparse_par_row |   0.809 | dgSPARSE   |
| email-Enron             | snap     |  32 |    0.765 |   2.122 | dgsparse_seq_row |   1.189 | cuSPARSE   |
| wiki-Vote               | snap     | 512 |    0.765 |   0.806 | dgsparse_rc_nnz  |   0.954 | cuSPARSE   |
| grid_d128_cov8          | grid     | 512 |    1.289 |   0.767 | dgsparse_par_row |   0.834 | dgSPARSE   |
| soc-Slashdot0811        | snap     |  32 |    0.772 |   1.557 | dgsparse_seq_row |   1.019 | cuSPARSE   |
| paper_er_m16_d10        | paper_er |  32 |    0.861 |   0.905 | dgsparse_seq_row |   0.773 | Sputnik    |
| grid_d64_cov1           | grid     |  32 |    0.883 |   0.850 | dgsparse_seq_row |   0.774 | Sputnik    |
| size_m16_d16_cov1       | size     |  32 |    0.791 |   1.030 | dgsparse_seq_row |   0.776 | Sputnik    |
| sx-mathoverflow         | snap     |  32 |    0.777 |   2.663 | dgsparse_seq_nnz |   1.829 | cuSPARSE   |
| loc-Brightkite          | snap     |  32 |    0.787 |   1.216 | dgsparse_seq_row |   0.858 | cuSPARSE   |
| email-Eu-core-temporal  | snap     | 512 |    0.795 |   1.070 | dgsparse_rc_nnz  |   0.997 | cuSPARSE   |
| grid_d128_cov8          | grid     | 128 |    1.284 |   0.798 | dgsparse_par_row |   0.996 | dgSPARSE   |
| wiki-RfA                | snap     | 128 |    0.799 |   0.955 | dgsparse_rc_nnz  |   0.907 | cuSPARSE   |
| ca-HepPh                | snap     | 128 |    0.851 |   1.267 | dgsparse_rc_nnz  |   0.802 | Sputnik    |
| grid_d4_cov0            | grid     |  32 |    0.921 |   0.854 | dgsparse_seq_row |   0.805 | Sputnik    |
| soc-sign-Slashdot090221 | snap     |  32 |    0.807 |   0.953 | dgsparse_seq_row |   0.807 | Sputnik    |
| soc-sign-Slashdot090216 | snap     |  32 |    0.808 |   0.958 | dgsparse_seq_row |   0.808 | cuSPARSE   |
| soc-sign-Slashdot081106 | snap     |  32 |    0.831 |   0.961 | dgsparse_seq_row |   0.809 | Sputnik    |
| as-caida                | snap     |  32 |    0.814 |   3.277 | dgsparse_seq_nnz |   3.525 | cuSPARSE   |
| p2p-Gnutella08          | snap     |  32 |    0.836 |   1.174 | dgsparse_seq_row |   0.814 | Sputnik    |
