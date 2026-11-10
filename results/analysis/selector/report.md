# Selector report

- **generated:** 2026-11-09 22:18
- **training run ids:** nov2026
- **training commit(s):** adca363c9265
- **training samples:** 546 (matrix, N) from 91 matrices
- **held-out geomean t_oracle/t_selected:** 0.935 on 159 samples from 27 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** 3-NN over a portfolio of up to 6 configs, chosen by leave-one-matrix-out CV on the training matrices (0.941; next best: 5-NN over a portfolio of up to 6 configs 0.941), trained on all 118 matrices
- **portfolio:** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0_sub16, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8, crc_cf1_rpb1_v1_ldg1_sw0_sub16, crc_cf2_rpb2_v1_ldg1_sw0_sub16

## Held-out matrices

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned selector (3-NN over a portfolio of up to 6 configs) | 0.935 [0.921, 0.948] | 0.677 |
| best single config on train (1, 4, 1, 32) | 0.777 [0.754, 0.801] | 0.419 |
| paper default (CF 2, RPB 8, VEC 1) | 0.831 [0.810, 0.851] | 0.397 |
| k-nearest neighbours (k = 5) over the portfolio | 0.920 [0.903, 0.936] | 0.550 |
| traffic-model rule (widest slice that fits half the L2) | 0.772 [0.744, 0.799] | 0.358 |
| best cuSPARSE algorithm | 0.965 [0.913, 1.024] | 0.523 |
| perfect choice within the portfolio (ceiling) | 0.980 | |

Leave-one-matrix-out over all 118 matrices: geomean 0.939, worst 0.527.

## Model selection (leave-one-matrix-out CV on the training matrices)

| model | CV geomean t_oracle / t_chosen |
|---|---|
| 3-NN over a portfolio of up to 6 configs | 0.941 |
| 5-NN over a portfolio of up to 6 configs | 0.941 |
| 9-NN over a portfolio of up to 6 configs | 0.932 |
| 3-NN over a portfolio of up to 4 configs | 0.923 |
| 5-NN over a portfolio of up to 4 configs | 0.921 |
| 9-NN over a portfolio of up to 4 configs | 0.919 |
| 1-NN over a portfolio of up to 6 configs | 0.917 |
| tree depth 5 (cost-weighted) over a portfolio of up to 6 configs | 0.909 |
| tree depth 4 over a portfolio of up to 6 configs | 0.908 |
| tree depth 5 over a portfolio of up to 6 configs | 0.907 |
| 1-NN over a portfolio of up to 4 configs | 0.906 |
| tree depth 4 (cost-weighted) over a portfolio of up to 4 configs | 0.901 |
| tree depth 3 over a portfolio of up to 6 configs | 0.897 |
| tree depth 5 (cost-weighted) over a portfolio of up to 4 configs | 0.896 |
| tree depth 5 over a portfolio of up to 4 configs | 0.893 |
| tree depth 3 over a portfolio of up to 4 configs | 0.886 |
| tree depth 2 (cost-weighted) over a portfolio of up to 4 configs | 0.884 |
| tree depth 4 over a portfolio of up to 4 configs | 0.878 |
| tree depth 3 (cost-weighted) over a portfolio of up to 4 configs | 0.871 |
| tree depth 4 (cost-weighted) over a portfolio of up to 6 configs | 0.871 |
| tree depth 3 (cost-weighted) over a portfolio of up to 6 configs | 0.867 |
| tree depth 2 over a portfolio of up to 6 configs | 0.842 |
| tree depth 2 over a portfolio of up to 4 configs | 0.834 |
| tree depth 2 (cost-weighted) over a portfolio of up to 6 configs | 0.812 |

## Deployed model

```
3-NN over 6 configs (crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0_sub16, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8, crc_cf1_rpb1_v1_ldg1_sw0_sub16, crc_cf2_rpb2_v1_ldg1_sw0_sub16); 705 training samples

```
