# XC: CPU bf16 GCN training (D-221, test C)

Drift = max over seeds |mode - f32| / f32 at the last epoch, per (graph, hidden). Threshold = max(GPU drift_f32 (O5g, torch_sparse vs ours_auto, fp32), 0.001). Departure = first epoch at which the per-epoch relative difference to f32 (max over seeds) exceeds the threshold.

## CPU fp32 spread (CSR vs COO SpMM): `f32_coo`

| graph | hidden | seeds | drift | threshold | GPU drift_f32 | GPU bf16 drift | departs at epoch | accept |
|---|---|---|---|---|---|---|---|---|
| amazon0601 | 64 | 3 | 3.15e-05 | 0.001 | 4.21e-05 | 7.38e-05 | never | yes |
| amazon0601 | 256 | 3 | 0.000217 | 0.001 | 0.00016 | 0.00015 | never | yes |
| citeseer | 64 | 3 | 0.0216 | 0.0173 | 0.0173 | 0.0113 | 26 | no |
| citeseer | 256 | 3 | 0.00322 | 0.0165 | 0.0165 | 0.0219 | 29 | yes |
| cora | 64 | 3 | 0.0394 | 0.0434 | 0.0434 | 0.0625 | 48 | yes |
| cora | 256 | 3 | 0.0286 | 0.0528 | 0.0528 | 0.0508 | 36 | yes |
| pubmed | 64 | 3 | 0.0377 | 0.00873 | 0.00873 | 0.523 | 88 | no |
| pubmed | 256 | 3 | 0.00287 | 0.0372 | 0.0372 | 0.0796 | never | yes |

## CPU bf16 (B rounded to bf16, fp32 accumulate): `cpu_bf16`

| graph | hidden | seeds | drift | threshold | GPU drift_f32 | GPU bf16 drift | departs at epoch | accept |
|---|---|---|---|---|---|---|---|---|
| amazon0601 | 64 | 3 | 3.3e-05 | 0.001 | 4.21e-05 | 7.38e-05 | never | yes |
| amazon0601 | 256 | 3 | 0.00023 | 0.001 | 0.00016 | 0.00015 | never | yes |
| citeseer | 64 | 3 | 0.0182 | 0.0173 | 0.0173 | 0.0113 | 23 | no |
| citeseer | 256 | 3 | 0.0131 | 0.0165 | 0.0165 | 0.0219 | 24 | yes |
| cora | 64 | 3 | 0.0722 | 0.0434 | 0.0434 | 0.0625 | 37 | no |
| cora | 256 | 3 | 0.0462 | 0.0528 | 0.0528 | 0.0508 | 32 | yes |
| pubmed | 64 | 3 | 0.047 | 0.00873 | 0.00873 | 0.523 | 59 | no |
| pubmed | 256 | 3 | 0.0197 | 0.0372 | 0.0372 | 0.0796 | never | yes |

## GPU-style bf16 emulation (H, SpMM output and backward in bf16): `gpu_style_bf16`

| graph | hidden | seeds | drift | threshold | GPU drift_f32 | GPU bf16 drift | departs at epoch | accept |
|---|---|---|---|---|---|---|---|---|
| amazon0601 | 64 | 3 | 4.59e-05 | 0.001 | 4.21e-05 | 7.38e-05 | never | yes |
| amazon0601 | 256 | 3 | 0.000221 | 0.001 | 0.00016 | 0.00015 | never | yes |
| citeseer | 64 | 3 | 0.02 | 0.0173 | 0.0173 | 0.0113 | 21 | no |
| citeseer | 256 | 3 | 0.0261 | 0.0165 | 0.0165 | 0.0219 | 20 | no |
| cora | 64 | 3 | 0.059 | 0.0434 | 0.0434 | 0.0625 | 42 | no |
| cora | 256 | 3 | 0.0604 | 0.0528 | 0.0528 | 0.0508 | 35 | no |
| pubmed | 64 | 3 | 0.38 | 0.00873 | 0.00873 | 0.523 | 45 | no |
| pubmed | 256 | 3 | 0.132 | 0.0372 | 0.0372 | 0.0796 | 83 | no |

## Verdicts (pre-registered, D-221)

- GPU bf16 rows that failed the bar (O5g, D-197): [('citeseer', 256), ('cora', 64), ('pubmed', 64), ('pubmed', 256)]
- C1 (CPU bf16 trains as well as fp32, cpu_bf16 passes on every (graph, hidden)): False
- C2 (emulation faithful, gpu_style_bf16 fails on at least one GPU-failed row): True
