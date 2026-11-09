# Rulebook selector report

- **generated:** 2026-11-09
- **training data:** X2 autotune sweep (474 samples from 79 training matrices) and the merge probe (48 cells from 12 matrices); provisional, refit on nov2026
- **row part, geomean t_oracle/t_chosen:** train 0.883, held-out 0.876 (160 samples from 27 matrices), leave-one-matrix-out 0.859 (training matrices)
- **R1 on the merge cells:** 0.991 (row only 0.871, merge only 0.855)

## Fitted parameters

| parameter | value | meaning |
|---|---|---|
| rho | 8 | skew threshold: skew = cov > rho |
| lam | 0.25 | bfit = K*N*4 <= lam * L2 (all of B fits in a share of L2) |
| ga | inf | N <= 16: sub 16 if mean_deg <= ga else 32 |
| gb | 6 | 16 < N <= 32: sub 16 if mean_deg <= gb else 32 |
| delta | 6 | VEC 2 if mean_deg <= delta (when B does not fit) |
| rbig | 4 | RPB when neither skewed nor B-fits |
| beta | 5 | R1: merge path if cov > beta |
| nu | inf | R1: ... and N <= nu |

Unmeasured choices (charged q = 0.5): 0 on the training samples, 0 on the held-out samples.

## Row part on held-out matrices

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| rulebook (row-split rules R2-R4) | 0.876 [0.858, 0.893] | 0.542 |
| deployed kNN (3-NN over a 6-config portfolio) | 0.936 [0.921, 0.950] | 0.549 |
| paper default (CF 2, RPB 8, VEC 1) | 0.833 [0.812, 0.854] | 0.396 |
| best single config on train (1, 4, 1, 32) | 0.780 [0.757, 0.803] | 0.418 |
| perfect choice within the kNN portfolio (ceiling) | 0.980 | |

The rulebook is 0.060 below the kNN on held-out matrices (target: within 0.03 and >= 0.90 absolute).

## Leave-one-matrix-out (refit per fold)

- Over the 79 training matrices: geomean 0.859, worst 0.327.
- Over all 106 matrices: geomean 0.860, worst 0.327.

## R1 on the merge cells

48 cells (matrix, N) from 12 matrices; q = min(row, merge) / chosen, with the best measured row split as the row time.

| policy | geomean q |
|---|---|
| row split only | 0.871 |
| merge path only | 0.855 |
| rule (beta 5, nu inf) | 0.991 |
| rule, leave-one-matrix-out | 0.982 |

## Rule frequencies (all X2 samples unless noted)

| rule | share |
|---|---|
| skew | 0.085 |
| bfit | 0.235 |
| sub 16 (N <= 32) | 0.604 |
| sub 32 (N <= 32) | 0.396 |
| VEC 4 | 0.062 |
| VEC 2 | 0.279 |
| VEC 1 | 0.659 |
| RPB 1 | 0.309 |
| RPB 4 | 0.691 |
| R1 merge (merge cells) | 0.417 |
| R1 merge (X2 samples) | 0.170 |
