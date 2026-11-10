# Rulebook selector report

- **generated:** 2026-11-10
- **training data:** Y2 autotune sweep (705 samples from 118 all matrices) and merge cells from results/raw/Y2/gpu_*.csv (522 cells from 87 matrices)
- **row part, geomean t_oracle/t_chosen:** train 0.894, held-out 0.884 (159 samples from 27 matrices), leave-one-matrix-out 0.887 (training matrices)
- **R1 on the merge cells:** 0.963 (row only 0.806, merge only 0.870)
- **R1 row time:** the kNN's pick, leave-one-matrix-out; 0 cells dropped
- **model:** fitted on ALL matrices (training + test): the held-out and train numbers below are in-sample; use --model train for honest ones

## Fitted parameters

| parameter | value | meaning |
|---|---|---|
| rho | 6 | skew threshold: skew = cov > rho |
| lam | 0.25 | bfit = K*N*4 <= lam * L2 (all of B fits in a share of L2) |
| ga | inf | N <= 16: sub 16 if mean_deg <= ga else 32 |
| gb | 6 | 16 < N <= 32: sub 16 if mean_deg <= gb else 32 |
| delta | 6 | VEC 2 if mean_deg <= delta (when B does not fit) |
| rbig | 4 | RPB when neither skewed nor B-fits |
| beta | 3 | R1: merge path if cov > beta |
| nu | inf | R1: ... and N <= nu |

Unmeasured choices (charged q = 0.5): 0 on the training samples, 0 on the held-out samples.

## Row part on held-out matrices (in-sample: --model all)

Test matrices: CollegeMsg, amazon0505, as-735, ca-GrQc, cit-HepTh, cit-Patents, citeseer, com-LiveJournal, cora, email-Eu-core-temporal, loc-Brightkite, loc-Gowalla, p2p-Gnutella04, p2p-Gnutella09, p2p-Gnutella25, pubmed, rmat_m18_d16, rmat_m18_d4, rmat_m18_d64, roadNet-CA, soc-LiveJournal1, soc-Slashdot0811, soc-sign-Slashdot081106, soc-sign-bitcoin-alpha, sx-superuser, web-Google, wiki-Talk

| policy | geomean t_oracle / t_chosen [95% CI] | worst |
|---|---|---|
| rulebook (row-split rules R2-R4) | 0.884 [0.865, 0.902] | 0.544 |
| deployed kNN (3-NN over a 6-config portfolio) | 0.935 [0.921, 0.948] | 0.677 |
| paper default (CF 2, RPB 8, VEC 1) | 0.831 [0.810, 0.851] | 0.397 |
| best single config on train (1, 4, 1, 32) | 0.777 [0.754, 0.801] | 0.419 |
| perfect choice within the kNN portfolio (ceiling) | 0.980 | |

The rulebook is 0.051 below the kNN on held-out matrices (target: within 0.03 and >= 0.90 absolute).

## Leave-one-matrix-out (refit per fold)

- Over the 91 training matrices: geomean 0.887, worst 0.334.
- Over all 118 matrices: geomean 0.889, worst 0.334.

## R1 on the merge cells

522 cells (matrix, N) from 87 matrices; q = min(row, merge) / chosen, with the kNN's pick, leave-one-matrix-out as the row time; 0 cells without a kNN time dropped.

| policy | geomean q |
|---|---|
| row split only | 0.806 |
| merge path only | 0.870 |
| rule (beta 3, nu inf) | 0.963 |
| rule, leave-one-matrix-out | 0.959 |

## Rule frequencies (all X2 samples unless noted)

| rule | share |
|---|---|
| skew | 0.221 |
| bfit | 0.211 |
| sub 16 (N <= 32) | 0.504 |
| sub 32 (N <= 32) | 0.496 |
| VEC 4 | 0.055 |
| VEC 2 | 0.255 |
| VEC 1 | 0.689 |
| RPB 1 | 0.410 |
| RPB 4 | 0.590 |
| R1 merge (merge cells) | 0.391 |
| R1 merge (X2 samples) | 0.391 |
