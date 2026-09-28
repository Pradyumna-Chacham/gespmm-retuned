# Selector report

- **generated:** 2026-09-27 20:58
- **training run ids:** pilot-20260927
- **training commit(s):** 6151f2c384c4-dirty, 940f296a63b4
- **training samples:** 60 (matrix, N) from 10 matrices
- **held-out geomean t_oracle/t_selected:** 0.796 on 36 samples from 6 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** depth 4 (LOMO-on-train scores 2: 0.876, 3: 0.876, 4: 0.914), trained on the 10 training-split matrices
- **portfolio (train split):** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0, crc_cf1_rpb1_v1_ldg1_sw0

## Held-out matrices

Test matrices: ca-HepPh, citeseer, cora, pubmed, rmat_m18_d16, roadNet-CA

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned selector | 0.796 [0.744, 0.846] | 0.401 |
| best single config on train (1, 4, 1) | 0.761 [0.715, 0.810] | 0.468 |
| paper default (CF 2, RPB 8, VEC 1) | 0.884 [0.853, 0.915] | 0.662 |
| best cuSPARSE algorithm | 0.862 [0.784, 0.957] | 0.531 |
| perfect choice within the portfolio (ceiling) | 0.912 | |

Leave-one-matrix-out over all 16 matrices: geomean 0.902, worst 0.429.

## Deployed tree

```
|--- log2_deg <= 6.50
|   |--- log2_M <= 19.90
|   |   |--- log2_M <= 17.00
|   |   |   |--- log2_N <= 6.50
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |   |   |--- log2_N >  6.50
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|   |   |--- log2_M >  17.00
|   |   |   |--- log2_deg <= 5.00
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |   |   |--- log2_deg >  5.00
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |--- log2_M >  19.90
|   |   |--- log2_deg <= 2.53
|   |   |   |--- log2_N <= 6.50
|   |   |   |   |--- class: crc_cf1_rpb1_v1_ldg1_sw0
|   |   |   |--- log2_N >  6.50
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |   |--- log2_deg >  2.53
|   |   |   |--- log2_N <= 6.50
|   |   |   |   |--- class: crc_cf1_rpb1_v1_ldg1_sw0
|   |   |   |--- log2_N >  6.50
|   |   |   |   |--- class: crc_cf1_rpb1_v1_ldg1_sw0
|--- log2_deg >  6.50
|   |--- class: crc_cf1_rpb1_v1_ldg1_sw0

```
