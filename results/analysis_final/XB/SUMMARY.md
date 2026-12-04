# XB: the CPU headline on other CPUs (D-221, test B)

Ours = `merge`; vendor bar = per-cell min of the vendor libraries present (skylake: MKL only; siena and turin: MKL and AOCL). Ratio = vendor time / our time, geomean over cells (> 1: ours faster). W/T/L with the headline's 3 % band.

## Overall

| CPU | matrices | cells | ours / MKL | ours / AOCL | ours / best vendor | bf16 / best vendor | W/T/L vs best |
|---|---|---|---|---|---|---|---|
| skylake (Intel(R) Xeon(R) Silver 4110 CPU @ 2.10GHz) | 118 | 708 | 0.829 | n/a | 0.829 | n/a | 93/136/479 |
| siena (AMD EPYC 8124P 16-Core Processor) | 118 | 708 | 1.203 | 1.277 | 1.036 | n/a | 393/70/245 |
| turin (AMD EPYC 9115 16-Core Processor) | 118 | 708 | 1.198 | 1.345 | 1.069 | 1.435 | 444/49/215 |

## By N

| CPU | N | cells | ours / MKL | ours / AOCL | ours / best vendor | W/T/L vs best |
|---|---|---|---|---|---|---|
| skylake | 16 | 118 | 0.750 | n/a | 0.750 | 3/3/112 |
| skylake | 32 | 118 | 0.750 | n/a | 0.750 | 5/7/106 |
| skylake | 64 | 118 | 0.769 | n/a | 0.769 | 8/12/98 |
| skylake | 128 | 118 | 0.838 | n/a | 0.838 | 11/28/79 |
| skylake | 256 | 118 | 0.930 | n/a | 0.930 | 35/41/42 |
| skylake | 512 | 118 | 0.964 | n/a | 0.964 | 31/45/42 |
| siena | 16 | 118 | 0.994 | 1.410 | 0.956 | 54/6/58 |
| siena | 32 | 118 | 1.147 | 1.300 | 0.993 | 66/6/46 |
| siena | 64 | 118 | 1.127 | 1.119 | 0.939 | 43/15/60 |
| siena | 128 | 118 | 1.258 | 1.204 | 1.026 | 64/16/38 |
| siena | 256 | 118 | 1.343 | 1.297 | 1.120 | 79/13/26 |
| siena | 512 | 118 | 1.398 | 1.356 | 1.204 | 87/14/17 |
| turin | 16 | 118 | 0.807 | 1.340 | 0.807 | 20/9/89 |
| turin | 32 | 118 | 1.107 | 1.492 | 1.066 | 69/10/39 |
| turin | 64 | 118 | 1.304 | 1.426 | 1.165 | 87/1/30 |
| turin | 128 | 118 | 1.343 | 1.327 | 1.142 | 92/7/19 |
| turin | 256 | 118 | 1.354 | 1.257 | 1.122 | 89/9/20 |
| turin | 512 | 118 | 1.393 | 1.242 | 1.164 | 87/13/18 |

## Verdicts (pre-registered, D-221)

- B1 (MKL may be faster on an Intel CPU; geomean MKL / ours < 0.99 on skylake): True
- B2 (CPU result not specific to Turin; ours / best vendor >= 1.00 on skylake and siena): False
