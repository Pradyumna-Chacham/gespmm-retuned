# Selector report

- **generated:** 2026-10-16 19:35
- **training run ids:** fb2026
- **training commit(s):** c2f025a0e19d
- **training samples:** 474 (matrix, N) from 79 matrices
- **held-out geomean t_oracle/t_selected:** 0.823 on 160 samples from 27 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** depth 4 (LOMO-on-train scores 2: 0.823, 3: 0.855, 4: 0.891), trained on all 106 matrices
- **portfolio (train split):** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0_sub16, crc_cf1_rpb1_v2_ldg1_sw0, crc_cf2_rpb4_v2_ldg1_sw0_sub8

## Held-out matrices

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned selector | 0.823 [0.787, 0.859] | 0.244 |
| best single config on train (1, 4, 1, 32) | 0.777 [0.754, 0.801] | 0.417 |
| paper default (CF 2, RPB 8, VEC 1) | 0.831 [0.810, 0.852] | 0.396 |
| k-nearest neighbours (k = 5) over the portfolio | 0.923 [0.906, 0.938] | 0.549 |
| traffic-model rule (widest slice that fits half the L2) | 0.773 [0.745, 0.801] | 0.357 |
| best cuSPARSE algorithm | 0.962 [0.909, 1.020] | 0.526 |
| perfect choice within the portfolio (ceiling) | 0.971 | |

Leave-one-matrix-out over all 106 matrices: geomean 0.894, worst 0.251.

## Deployed tree

```
|--- log2_M <= 18.00
|   |--- frac_lt32 <= 1.00
|   |   |--- log2_M <= 13.78
|   |   |   |--- log2_deg <= 2.47
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0
|   |   |   |--- log2_deg >  2.47
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0
|   |   |--- log2_M >  13.78
|   |   |   |--- cov <= 5.35
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|   |   |   |--- cov >  5.35
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0
|   |--- frac_lt32 >  1.00
|   |   |--- log2_M <= 15.55
|   |   |   |--- log2_N <= 4.50
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0_sub16
|   |   |   |--- log2_N >  4.50
|   |   |   |   |--- class: crc_cf2_rpb4_v2_ldg1_sw0_sub8
|   |   |--- log2_M >  15.55
|   |   |   |--- log2_N <= 5.50
|   |   |   |   |--- class: crc_cf2_rpb4_v2_ldg1_sw0_sub8
|   |   |   |--- log2_N >  5.50
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|--- log2_M >  18.00
|   |--- log2_N <= 5.50
|   |   |--- cov <= 1.96
|   |   |   |--- frac_lt32 <= 0.46
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0_sub16
|   |   |   |--- frac_lt32 >  0.46
|   |   |   |   |--- class: crc_cf2_rpb4_v2_ldg1_sw0_sub8
|   |   |--- cov >  1.96
|   |   |   |--- log2_deg <= 5.40
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|   |   |   |--- log2_deg >  5.40
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0
|   |--- log2_N >  5.50
|   |   |--- log2_M <= 18.01
|   |   |   |--- cov <= 4.97
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0_sub16
|   |   |   |--- cov >  4.97
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0
|   |   |--- log2_M >  18.01
|   |   |   |--- log2_deg <= 1.52
|   |   |   |   |--- class: crc_cf2_rpb4_v2_ldg1_sw0_sub8
|   |   |   |--- log2_deg >  1.52
|   |   |   |   |--- class: crc_cf1_rpb1_v2_ldg1_sw0

```
