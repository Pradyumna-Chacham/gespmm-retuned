# Selector report

- **generated:** 2026-10-17 16:57
- **training run ids:** fb2026
- **training commit(s):** c2f025a0e19d, c2f025a0e19d-dirty
- **training samples:** 474 (matrix, N) from 79 matrices
- **held-out geomean t_oracle/t_selected:** 0.935 on 160 samples from 27 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** 3-NN over a portfolio of up to 6 configs, chosen by leave-one-matrix-out CV on the training matrices (0.935; next best: 5-NN over a portfolio of up to 6 configs 0.931), trained on all 106 matrices
- **portfolio:** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0_sub16, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8, crc_cf2_rpb2_v1_ldg1_sw0_sub16, crc_cf2_rpb1_v4_ldg1_sw0

## Held-out matrices

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned selector (3-NN over a portfolio of up to 6 configs) | 0.935 [0.920, 0.950] | 0.549 |
| best single config on train (1, 4, 1, 32) | 0.777 [0.754, 0.801] | 0.417 |
| paper default (CF 2, RPB 8, VEC 1) | 0.831 [0.810, 0.852] | 0.396 |
| k-nearest neighbours (k = 5) over the portfolio | 0.922 [0.905, 0.938] | 0.549 |
| traffic-model rule (widest slice that fits half the L2) | 0.773 [0.745, 0.801] | 0.357 |
| best cuSPARSE algorithm | 0.962 [0.909, 1.020] | 0.525 |
| perfect choice within the portfolio (ceiling) | 0.980 | |

Leave-one-matrix-out over all 106 matrices: geomean 0.943, worst 0.493.

## Model selection (leave-one-matrix-out CV on the training matrices)

| model | CV geomean t_oracle / t_chosen |
|---|---|
| 3-NN over a portfolio of up to 6 configs | 0.935 |
| 5-NN over a portfolio of up to 6 configs | 0.931 |
| 9-NN over a portfolio of up to 6 configs | 0.927 |
| 3-NN over a portfolio of up to 4 configs | 0.927 |
| 5-NN over a portfolio of up to 4 configs | 0.926 |
| 1-NN over a portfolio of up to 6 configs | 0.922 |
| 9-NN over a portfolio of up to 4 configs | 0.921 |
| tree depth 4 over a portfolio of up to 6 configs | 0.917 |
| tree depth 5 over a portfolio of up to 6 configs | 0.917 |
| 1-NN over a portfolio of up to 4 configs | 0.915 |
| tree depth 3 over a portfolio of up to 6 configs | 0.909 |
| tree depth 4 (cost-weighted) over a portfolio of up to 4 configs | 0.904 |
| tree depth 5 (cost-weighted) over a portfolio of up to 4 configs | 0.901 |
| tree depth 4 (cost-weighted) over a portfolio of up to 6 configs | 0.899 |
| tree depth 5 (cost-weighted) over a portfolio of up to 6 configs | 0.894 |
| tree depth 5 over a portfolio of up to 4 configs | 0.894 |
| tree depth 4 over a portfolio of up to 4 configs | 0.891 |
| tree depth 2 over a portfolio of up to 6 configs | 0.886 |
| tree depth 3 (cost-weighted) over a portfolio of up to 6 configs | 0.875 |
| tree depth 3 (cost-weighted) over a portfolio of up to 4 configs | 0.866 |
| tree depth 2 (cost-weighted) over a portfolio of up to 6 configs | 0.863 |
| tree depth 3 over a portfolio of up to 4 configs | 0.855 |
| tree depth 2 (cost-weighted) over a portfolio of up to 4 configs | 0.824 |
| tree depth 2 over a portfolio of up to 4 configs | 0.823 |

## Deployed model

```
3-NN over 6 configs (crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0_sub16, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8, crc_cf2_rpb2_v1_ldg1_sw0_sub16, crc_cf2_rpb1_v4_ldg1_sw0); 634 training samples

```
