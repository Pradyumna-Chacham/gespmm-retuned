# G9: end-to-end GCN (2 layers, 200 epochs) against torch.sparse, DGL and PyG

83 cells (gpu × graph × hidden); OOM rows 19; rows failing the first-epoch check 0.
Ratios are baseline ÷ ours (> 1: ours faster), geomean over cells.

## Per-epoch time

| gpu | hidden | cells | auto ÷ best ext | min | max | paper ÷ best ext | auto vs torch_sparse | auto vs dgl | auto vs pyg_sparse | auto vs pyg_scatter | best ext (count) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4060ti | 16 | 9 | 1.335 | 1.10 | 1.92 | 1.295 | 2.15 | 1.41 | – | 2.21 | dgl 6, pyg_scatter 3 |
| 4060ti | 64 | 9 | 1.328 | 1.13 | 1.88 | 1.257 | 1.95 | 1.38 | – | 2.65 | dgl 7, pyg_scatter 2 |
| 4060ti | 256 | 8 | 1.338 | 1.14 | 2.27 | 1.250 | 1.69 | 1.37 | – | 2.33 | dgl 7, pyg_scatter 1 |
| 5060ti | 16 | 10 | 2.032 | 1.09 | 3.48 | 1.835 | 3.01 | – | 2.07 | 4.15 | pyg_sparse 9, torch_sparse 1 |
| 5060ti | 64 | 9 | 1.773 | 1.09 | 2.63 | 1.582 | 2.31 | – | 1.85 | 3.88 | pyg_sparse 7, torch_sparse 2 |
| 5060ti | 256 | 8 | 1.540 | 1.15 | 2.26 | 1.398 | 1.71 | – | 1.82 | 2.49 | torch_sparse 5, pyg_sparse 3 |
| rtx6000 | 16 | 10 | 1.463 | 1.09 | 1.98 | 1.357 | 2.27 | – | 1.51 | 4.21 | pyg_sparse 8, torch_sparse 2 |
| rtx6000 | 64 | 10 | 1.546 | 1.08 | 2.14 | 1.393 | 2.24 | – | 1.64 | 4.81 | pyg_sparse 8, torch_sparse 2 |
| rtx6000 | 256 | 10 | 1.395 | 1.10 | 1.69 | 1.360 | 1.63 | – | 1.57 | 3.55 | torch_sparse 6, pyg_sparse 4 |
| all | all | 83 | 1.519 | 1.08 | 3.48 | 1.410 | 2.09 | 1.39 | 1.73 | 3.41 | pyg_sparse 39, dgl 20, torch_sparse 18, pyg_scatter 6 |

## Aggregation (one A·H)

| gpu | hidden | cells | auto ÷ best ext | min | max | paper ÷ best ext | auto vs torch_sparse | auto vs dgl | auto vs pyg_sparse | auto vs pyg_scatter | best ext (count) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4060ti | 16 | 9 | 1.554 | 1.15 | 2.94 | 1.316 | 1.55 | 2.69 | – | 5.25 | torch_sparse 9 |
| 4060ti | 64 | 9 | 1.485 | 1.15 | 2.45 | 1.313 | 1.49 | 2.22 | – | 6.94 | torch_sparse 9 |
| 4060ti | 256 | 8 | 1.655 | 1.15 | 3.23 | 1.493 | 1.68 | 2.24 | – | 6.74 | torch_sparse 7, dgl 1 |
| 5060ti | 16 | 10 | 1.948 | 1.28 | 3.20 | 1.470 | 1.96 | – | 3.22 | 7.64 | torch_sparse 9, pyg_sparse 1 |
| 5060ti | 64 | 9 | 1.497 | 1.22 | 2.40 | 1.216 | 1.50 | – | 2.81 | 7.13 | torch_sparse 9 |
| 5060ti | 256 | 8 | 1.576 | 0.97 | 2.76 | 1.363 | 1.60 | – | 3.60 | 6.92 | torch_sparse 7, pyg_sparse 1 |
| rtx6000 | 16 | 10 | 1.693 | 1.03 | 2.81 | 1.225 | 1.79 | – | 2.73 | 10.60 | torch_sparse 8, pyg_sparse 2 |
| rtx6000 | 64 | 10 | 1.326 | 1.10 | 1.88 | 1.076 | 1.37 | – | 2.33 | 7.48 | torch_sparse 8, pyg_sparse 2 |
| rtx6000 | 256 | 10 | 1.278 | 1.03 | 1.96 | 1.264 | 1.28 | – | 2.44 | 6.26 | torch_sparse 10 |
| all | all | 83 | 1.544 | 0.97 | 3.23 | 1.293 | 1.56 | 2.38 | 2.80 | 7.19 | torch_sparse 76, pyg_sparse 6, dgl 1 |

## Real graphs only (no grid)

- epoch: auto ÷ best ext 1.460 over 74 cells; auto < best ext in 0 cells
- agg: auto ÷ best ext 1.475 over 74 cells; auto < best ext in 1 cells

## SpMM share of an epoch (median over cells)

| gpu | ours_auto | ours_paper | torch_sparse | dgl | pyg_sparse | pyg_scatter |
|---|---|---|---|---|---|---|
| 4060ti | 0.22 | 0.22 | 0.15 | 0.42 | nan | 0.51 |
| 5060ti | 0.30 | 0.48 | 0.24 | nan | 0.60 | 0.60 |
| rtx6000 | 0.28 | 0.31 | 0.22 | nan | 0.53 | 0.70 |

## auto ÷ paper configuration (aggregation; < 1 means the paper CF was faster)

- 4060ti: geomean 1.141; worst cora h64 0.88, cora h256 0.88, citeseer h64 0.88
- 5060ti: geomean 1.242; worst citeseer h16 0.85, pubmed h64 0.94, citeseer h64 0.94
- rtx6000: geomean 1.198; worst amazon0601 h16 0.62, amazon0601 h256 0.69, grid_d16_cov1 h256 0.73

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

