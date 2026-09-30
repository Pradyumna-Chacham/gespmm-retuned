# Selector report

- **generated:** 2026-09-28 19:35
- **training run ids:** pilot-20260927
- **training commit(s):** 940f296a63b4, 9ca62e726cd4-dirty
- **training samples:** 60 (matrix, N) from 10 matrices
- **held-out geomean t_oracle/t_selected:** 0.796 on 36 samples from 6 matrices
- **features:** log2_deg, cov, log2_N, frac_lt32, log2_M
- **deployed model:** depth 4 (LOMO-on-train scores 2: 0.876, 3: 0.876, 4: 0.914), trained on all 16 matrices
- **portfolio (train split):** crc_cf2_rpb8_v1_ldg1_sw0, crc_cf1_rpb4_v1_ldg1_sw0, crc_cf1_rpb1_v1_ldg1_sw0

## Held-out matrices

Test matrices: ca-HepPh, citeseer, cora, pubmed, rmat_m18_d16, roadNet-CA

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| learned selector | 0.796 [0.744, 0.846] | 0.401 |
| best single config on train (1, 4, 1, 32) | 0.761 [0.715, 0.810] | 0.468 |
| paper default (CF 2, RPB 8, VEC 1) | 0.884 [0.853, 0.915] | 0.662 |
| k-nearest neighbours (k = 5) over the portfolio | 0.843 [0.805, 0.880] | 0.650 |
| traffic-model rule (widest slice that fits half the L2) | 0.799 [0.753, 0.846] | 0.541 |
| best cuSPARSE algorithm | 0.860 [0.781, 0.955] | 0.531 |
| perfect choice within the portfolio (ceiling) | 0.912 | |

Leave-one-matrix-out over all 16 matrices: geomean 0.902, worst 0.429.

## Deployed tree

```
|--- log2_M <= 15.13
|   |--- log2_N <= 5.50
|   |   |--- frac_lt32 <= 0.99
|   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |   |--- frac_lt32 >  0.99
|   |   |   |--- class: crc_cf1_rpb1_v4_ldg1_sw0
|   |--- log2_N >  5.50
|   |   |--- log2_M <= 13.91
|   |   |   |--- class: crc_cf1_rpb1_v4_ldg1_sw0
|   |   |--- log2_M >  13.91
|   |   |   |--- class: crc_cf1_rpb1_v4_ldg1_sw0
|--- log2_M >  15.13
|   |--- cov <= 5.48
|   |   |--- log2_M <= 17.00
|   |   |   |--- log2_N <= 6.50
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |   |   |--- log2_N >  6.50
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|   |   |--- log2_M >  17.00
|   |   |   |--- log2_deg <= 1.74
|   |   |   |   |--- class: crc_cf1_rpb1_v4_ldg1_sw0
|   |   |   |--- log2_deg >  1.74
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0
|   |--- cov >  5.48
|   |   |--- log2_N <= 6.50
|   |   |   |--- class: crc_cf1_rpb1_v4_ldg1_sw0
|   |   |--- log2_N >  6.50
|   |   |   |--- log2_M <= 19.60
|   |   |   |   |--- class: crc_cf2_rpb8_v1_ldg1_sw0
|   |   |   |--- log2_M >  19.60
|   |   |   |   |--- class: crc_cf1_rpb4_v1_ldg1_sw0

```
