# G9: end-to-end GCN (2 layers, 200 epochs) against torch.sparse, DGL and PyG

83 cells (gpu × graph × hidden); OOM rows 19; rows failing the first-epoch check 0.
Ratios are baseline ÷ ours (> 1: ours faster), geomean over cells.

## Per-epoch time

| gpu | hidden | cells | auto ÷ best ext | min | max | paper ÷ best ext | auto vs torch_sparse | auto vs dgl | auto vs pyg_sparse | auto vs pyg_scatter | best ext (count) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4060ti | 16 | 9 | 1.258 | 1.09 | 1.81 | 1.231 | 1.99 | 1.29 | – | 2.13 | dgl 8, pyg_scatter 1 |
| 4060ti | 64 | 9 | 1.254 | 1.08 | 1.85 | 1.192 | 1.81 | 1.28 | – | 2.61 | dgl 8, pyg_scatter 1 |
| 4060ti | 256 | 8 | 1.289 | 1.04 | 2.24 | 1.196 | 1.57 | 1.29 | – | 2.43 | dgl 8 |
| 5060ti | 16 | 10 | 2.000 | 1.07 | 3.42 | 1.834 | 2.95 | – | 2.04 | 4.06 | pyg_sparse 9, torch_sparse 1 |
| 5060ti | 64 | 9 | 1.754 | 1.06 | 2.63 | 1.583 | 2.27 | – | 1.84 | 3.82 | pyg_sparse 7, torch_sparse 2 |
| 5060ti | 256 | 8 | 1.535 | 1.17 | 2.26 | 1.396 | 1.70 | – | 1.81 | 2.49 | torch_sparse 5, pyg_sparse 3 |
| rtx6000 | 16 | 10 | 1.407 | 1.06 | 2.00 | 1.345 | 2.17 | – | 1.46 | 4.01 | pyg_sparse 8, torch_sparse 2 |
| rtx6000 | 64 | 10 | 1.504 | 1.04 | 2.12 | 1.386 | 2.16 | – | 1.60 | 4.65 | pyg_sparse 8, torch_sparse 2 |
| rtx6000 | 256 | 10 | 1.389 | 1.04 | 1.72 | 1.363 | 1.62 | – | 1.56 | 3.52 | torch_sparse 6, pyg_sparse 4 |
| all | all | 83 | 1.476 | 1.04 | 3.42 | 1.386 | 2.01 | 1.28 | 1.70 | 3.34 | pyg_sparse 39, dgl 24, torch_sparse 18, pyg_scatter 2 |

## Aggregation (one A·H)

| gpu | hidden | cells | auto ÷ best ext | min | max | paper ÷ best ext | auto vs torch_sparse | auto vs dgl | auto vs pyg_sparse | auto vs pyg_scatter | best ext (count) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4060ti | 16 | 9 | 1.604 | 1.18 | 2.40 | 1.352 | 1.60 | 2.41 | – | 4.92 | torch_sparse 9 |
| 4060ti | 64 | 9 | 1.526 | 1.20 | 2.47 | 1.337 | 1.53 | 1.97 | – | 7.18 | torch_sparse 9 |
| 4060ti | 256 | 8 | 1.629 | 1.12 | 3.19 | 1.419 | 1.70 | 1.92 | – | 9.15 | torch_sparse 7, dgl 1 |
| 5060ti | 16 | 10 | 1.912 | 1.31 | 3.15 | 1.475 | 1.92 | – | 3.14 | 7.45 | torch_sparse 8, pyg_sparse 2 |
| 5060ti | 64 | 9 | 1.445 | 1.08 | 2.39 | 1.212 | 1.44 | – | 2.74 | 6.87 | torch_sparse 9 |
| 5060ti | 256 | 8 | 1.598 | 1.05 | 2.66 | 1.362 | 1.62 | – | 3.68 | 7.25 | torch_sparse 7, pyg_sparse 1 |
| rtx6000 | 16 | 10 | 1.536 | 0.76 | 2.80 | 1.221 | 1.62 | – | 2.44 | 9.56 | torch_sparse 7, pyg_sparse 3 |
| rtx6000 | 64 | 10 | 1.205 | 0.90 | 1.89 | 1.080 | 1.24 | – | 2.13 | 6.78 | torch_sparse 8, pyg_sparse 2 |
| rtx6000 | 256 | 10 | 1.271 | 0.96 | 1.72 | 1.277 | 1.27 | – | 2.44 | 6.17 | torch_sparse 10 |
| all | all | 83 | 1.507 | 0.76 | 3.19 | 1.294 | 1.53 | 2.10 | 2.69 | 7.03 | torch_sparse 74, pyg_sparse 8, dgl 1 |

## Real graphs only (no grid)

- epoch: auto ÷ best ext 1.412 over 74 cells; auto < best ext in 0 cells
- agg: auto ÷ best ext 1.435 over 74 cells; auto < best ext in 5 cells

## SpMM share of an epoch (median over cells)

| gpu | ours_auto | ours_paper | torch_sparse | dgl | pyg_sparse | pyg_scatter |
|---|---|---|---|---|---|---|
| 4060ti | 0.19 | 0.22 | 0.15 | 0.30 | nan | 0.51 |
| 5060ti | 0.30 | 0.48 | 0.24 | nan | 0.60 | 0.60 |
| rtx6000 | 0.29 | 0.31 | 0.22 | nan | 0.52 | 0.72 |

## auto ÷ paper configuration (aggregation; < 1 means the paper CF was faster)

- 4060ti: geomean 1.159; worst citeseer h64 0.86, citeseer h16 0.86, pubmed h64 0.93
- 5060ti: geomean 1.224; worst citeseer h16 0.87, citeseer h64 0.92, web-Google h16 0.95
- rtx6000: geomean 1.118; worst amazon0601 h16 0.62, web-Google h16 0.67, amazon0601 h256 0.68

## OOM

| gpu     | graph            |   hidden | backend      |
|:--------|:-----------------|---------:|:-------------|
| 4060ti  | grid_d16_cov1    |      256 | pyg_scatter  |
| 4060ti  | web-Google       |      256 | pyg_scatter  |
| 4060ti  | roadNet-CA       |      256 | pyg_scatter  |
| 4060ti  | wiki-Talk        |      256 | pyg_scatter  |
| 4060ti  | cit-Patents      |       64 | pyg_scatter  |
| 4060ti  | cit-Patents      |      256 | torch_sparse |
| 4060ti  | soc-LiveJournal1 |       16 | torch_sparse |
| 4060ti  | soc-LiveJournal1 |       64 | torch_sparse |
| 4060ti  | soc-LiveJournal1 |      256 | torch_sparse |
| 5060ti  | grid_d16_cov1    |      256 | pyg_scatter  |
| 5060ti  | web-Google       |      256 | pyg_scatter  |
| 5060ti  | roadNet-CA       |      256 | pyg_scatter  |
| 5060ti  | wiki-Talk        |      256 | pyg_scatter  |
| 5060ti  | cit-Patents      |       64 | pyg_scatter  |
| 5060ti  | cit-Patents      |      256 | torch_sparse |
| 5060ti  | soc-LiveJournal1 |       16 | pyg_scatter  |
| 5060ti  | soc-LiveJournal1 |       64 | torch_sparse |
| 5060ti  | soc-LiveJournal1 |      256 | torch_sparse |
| rtx6000 | soc-LiveJournal1 |      256 | pyg_scatter  |

