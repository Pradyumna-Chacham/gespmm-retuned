# Selector report

- **generated:** 2026-11-26 17:10
- **training run ids:** 20261126-154402-c10-4192556, 20261126-154402-c50-2670775, 20261126-154402-c52-2450439, 20261126-154402-c7-626137
- **training commit(s):** 14b9170a0b27
- **training samples:** 546 (matrix, N) from 91 matrices
- **held-out geomean t_oracle/t_selected:** 0.927 on 159 samples from 27 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** 5-NN over a portfolio of up to 10 configs, chosen by leave-one-matrix-out CV on the training matrices (0.923; next best: 5-NN over a portfolio of up to 8 configs 0.922), trained on all 118 matrices
- **portfolio:** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8_mp32, crc_cf1_rpb2_v1_ldg1_sw0, crc_cf2_rpb4_v4_ldg1_sw0_mp32, crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp128, crc_cf2_rpb2_v1_ldg1_sw0_sub8, crc_cf2_rpb1_v4_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_mp128, crc_cf2_rpb4_v1_ldg1_sw0_sub16
- **row-only model:** 5-NN over a portfolio of up to 8 configs over row-split configs against the row-split oracle, chosen by leave-one-matrix-out CV on the training matrices (0.948); portfolio: crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb2_v1_ldg1_sw0, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb2_v1_ldg1_sw0_sub8, crc_cf1_rpb1_v1_ldg1_sw0_sub16, crc_cf2_rpb4_v1_ldg1_sw0_sub16, crc_cf2_rpb1_v4_ldg1_sw0

## Held-out matrices

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned model, merge members allowed = `auto` (5-NN over a portfolio of up to 10 configs) | 0.927 [0.912, 0.942] | 0.625 |
| dedicated row-split model = `selector` (5-NN over a portfolio of up to 8 configs) | 0.759 [0.714, 0.804] | 0.207 |
| old `selector` (the sweep's own `selector` rows, same cells) | 0.774 [0.730, 0.818] | 0.208 |
| old `auto` (R1 merge config, else 3-NN over row splits; the sweep's own `auto` rows) | 0.897 [0.877, 0.915] | 0.498 |
| best single config on train (1, 2, 1, 32) | 0.626 [0.586, 0.666] | 0.152 |
| paper default (CF 2, RPB 8, VEC 1) | 0.742 [0.687, 0.797] | 0.150 |
| k-nearest neighbours (k = 5) over the portfolio | 0.863 [0.845, 0.881] | 0.598 |
| traffic-model rule (widest slice that fits half the L2) | nan [nan, nan] | nan |
| best cuSPARSE algorithm | 0.785 [0.759, 0.811] | 0.342 |
| perfect choice within the portfolio (ceiling) | 0.964 | |

- held-out, all (159 samples, 27 matrices): geomean t_oracle/t_chosen 0.927
- held-out, real graphs (snap + gnn; 141 samples, 24 matrices): 0.940
- LOMO, all (705 samples): 0.938, worst 0.450
- LOMO, real graphs (399 samples): 0.936
- held-out `auto` speedup over best cuSPARSE (geomean t_cusparse_best / t_auto; the deployable estimate), all: 1.182, real graphs: 1.184
- same cells, old `auto` rows: all 1.143, real graphs 1.131 (cells with an old `auto` row: 159 of 159)
- held-out row model (`selector`) vs the all-config oracle: all 0.759, real 0.783; vs the row-split oracle: all 0.939, real 0.953
- old `selector` rows (same cells; 159 of 159 have one) vs the all-config oracle: all 0.774, real 0.795; vs the row-split oracle: all 0.958, real 0.968
- held-out geomean t_oracle/t_chosen, row-only model (`selector`): all 0.759, real 0.783; old `auto`: all 0.897, real 0.899

Leave-one-matrix-out over all 118 matrices: geomean 0.938, worst 0.450.

## Model selection (leave-one-matrix-out CV on the training matrices)

| model | CV geomean t_oracle / t_chosen |
|---|---|
| 5-NN over a portfolio of up to 10 configs | 0.923 |
| 5-NN over a portfolio of up to 8 configs | 0.922 |
| 3-NN over a portfolio of up to 10 configs | 0.922 |
| 3-NN over a portfolio of up to 8 configs | 0.922 |
| 9-NN over a portfolio of up to 10 configs | 0.918 |
| 3-NN over a portfolio of up to 6 configs | 0.918 |
| 9-NN over a portfolio of up to 8 configs | 0.918 |
| 5-NN over a portfolio of up to 6 configs | 0.918 |
| 9-NN over a portfolio of up to 6 configs | 0.915 |
| 3-NN over a portfolio of up to 4 configs | 0.904 |
| 5-NN over a portfolio of up to 4 configs | 0.903 |
| 9-NN over a portfolio of up to 4 configs | 0.902 |
| 1-NN over a portfolio of up to 6 configs | 0.899 |
| 1-NN over a portfolio of up to 10 configs | 0.896 |
| 1-NN over a portfolio of up to 8 configs | 0.895 |
| 1-NN over a portfolio of up to 4 configs | 0.886 |

## Deployed model

```
5-NN over 9 configs (crc_cf2_rpb8_v1_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8_mp32, crc_cf1_rpb2_v1_ldg1_sw0, crc_cf2_rpb4_v4_ldg1_sw0_mp32, crc_cf2_rpb2_v1_ldg1_sw0_sub16_mp128, crc_cf2_rpb2_v1_ldg1_sw0_sub8, crc_cf2_rpb1_v4_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_mp128, crc_cf2_rpb4_v1_ldg1_sw0_sub16); 705 training samples

```
