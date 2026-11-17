# Slides: why our kernel beats the authors' at the same settings (D-181, D-182)

Slide-ready material for the Dec 7 deck and report. Every number below comes from committed data:
- `results/raw/D181/`: the one-change-at-a-time experiment on the 5060 Ti.
- `results/raw/D181_4060ti/`: the same experiment on the 4060 Ti.
- `results/raw/X1`, `X13_*`: the first campaign's five-GPU runs.
- `results/raw/X6`: Nsight Compute counters.

Regenerate the figures with:

    .venv/bin/python report/slides/make_codegen_figs.py

## One-sentence takeaway

The authors' kernel loses on Blackwell because the CUDA compiler does not unroll its inner loop for that GPU, so each warp waits on one memory load at a time. Rewriting three source lines makes it as fast as ours. The hardware and the CRC algorithm are not the cause.

---

## Slide 1: The puzzle

**Title:** Same algorithm, same settings, up to 2× slower

- Our kernel and the authors' run the same algorithm at the same settings (CF 1 or 2, 8 rows per block, plain loads).
- On the RTX 5060 Ti, the authors' code takes 2.05× / 1.98× our time at N = 16 and 1.47× / 1.21× at N = 512 (CF 1 / CF 2, 20 matrices).
- On the four older GPUs (Pascal, Turing, Ampere, Ada) the gap is gone: the authors' code takes 0.82–1.00× our time.

**Figure:** `fig/codegen_cross_gpu.png`

**Speaker note:** "Same binary on every GPU. Only Blackwell shows the gap, so something about how the code was compiled for Blackwell matters."

---

## Slide 2: Same work, more waiting

**Title:** It moves the same data and runs the same instructions, but waits twice as long

Nsight Compute, 18 matrices, CF 1, 5060 Ti (authors' vs ours):

| | authors' | ours |
|---|---|---|
| DRAM bytes read | 1.00× | 1.00× |
| L1 / L2 hit rate (N = 512) | 8% / 64% | 8% / 64% |
| occupancy | 100% (6 blocks/SM) | 100% |
| instructions executed | 0.95× | 1.00× |
| cycles stalled on a memory load, per instruction issued | **22–26** | **11–15** |
| instructions per cycle | **0.6×** | 1.00× |
| time | **1.5–1.8×** | 1.00× |

**Speaker note:** "Neither memory traffic nor occupancy explains it. The authors' kernel isn't keeping enough loads in flight."

---

## Slide 3: The machine code

**Title:** The compiler unrolls our loop and not theirs (on Blackwell)

Inner loop, sm_120 SASS (simplified):

```
authors' (spmm_test1)              ours (crc<1,8,1>)
loop:                               loop (unrolled ×8):
  LDS  col                            LDS col0..col7
  LDG  B[col]      <- 1 load          LDG B[col0] ... LDG B[col7]   <- 8 loads in flight
  LDS  val                            FFMA ×8
  FFMA (waits for the LDG)            branch
  branch
```

Load instructions per kernel, from the same nvcc 12.9 build:

| GPU architecture | authors' CF 1 | authors' CF 2 | ours CF 1 | ours CF 2 |
|---|---|---|---|---|
| sm_61 / 75 / 86 / 89 (Pascal → Ada) | **68** (unrolled) | 82 | 12 | 19 |
| sm_120 (Blackwell) | **8** (not unrolled) | 10 | 36 | 19 |

**Speaker note:** "Same source, same compiler. For older GPUs it unrolls the authors' loop; for Blackwell it doesn't. One load in flight per warp means every nonzero pays a full memory latency."

**Hardware check on the 4060 Ti (D-182)**, the same experiment compiled for sm_89 (8 matrices, authors' time ÷ ours):

| | N = 16 | 32 | 64 | 128 | 512 |
|---|---|---|---|---|---|
| CF 1 as published | 0.91 | 0.92 | 0.92 | 0.93 | 0.95 |
| + simple loop bound | 0.91 | 0.92 | 0.92 | 0.93 | 0.95 |
| CF 2 as published | 0.95 | 0.97 | 0.99 | 0.99 | 1.00 |

On Ada the fix changes nothing, because the loop is already unrolled (68 LDG with or without it).

---

## Slide 4: The cause, in source

**Title:** Three source lines account for the whole gap

1. **Loop bound** (CF 1 and CF 2): `for (kk = 0; kk < 32 && jj + kk < hb; kk++)` has two exit conditions, and the Blackwell back end won't unroll it. Written as `kk < min(32, hb - jj)` it unrolls by 8.
2. **Last column block** (CF 2): `if (blockIdx.y != gridDim.y - 1)` sends the last column block of every row down the bounds-checked loop, even when that block lies fully inside N.
   - At CF 2 a block is 64 columns wide, so that's every block at N ≤ 64, half at N = 128 and an eighth at N = 512.
   - Ours checks whether the block is actually full (`full`).
3. **Bounds test per nonzero** (CF 2): that loop wraps every nonzero in `if (nout > 0)` / `if (nout > 1)`, one branch each, so loads still issue one at a time. Testing once per 32-nonzero tile fixes it.

`__restrict__` (the usual suspect) makes no difference (≤ 0.3%).

**Figure:** `fig/codegen_ablation.png`

5060 Ti, 8 matrices, median of 30 runs (authors' time ÷ ours):

| change | N = 16 | 32 | 64 | 128 | 512 |
|---|---|---|---|---|---|
| CF 1 as published | 1.80 | 1.78 | 1.67 | 1.53 | 1.29 |
| + simple loop bound | **1.08** | **1.07** | **1.05** | **1.01** | **0.95** |
| CF 2 as published | 1.69 | 1.63 | 1.39 | 1.29 | 1.14 |
| + loop bound + fast path for full blocks | 1.65 | 1.62 | **0.96** | **0.96** | **0.97** |
| + bounds test once per tile | **0.90** | **0.92** | 0.99 | 0.97 | 0.98 |

Every variant's output is bit-identical to ours (same summation order).

---

## Slide 5: What this changes in our conclusions

**Title:** "CRC fails on Blackwell" was a compiler effect

- Our first campaign reported that the authors' CRC kernel is 1.40× slower than their naive one on the 5060 Ti, and blamed the larger cache for doing CRC's job.
- With well-compiled code, CRC still beats naive on Blackwell. Time ÷ naive at N = 512:

  | | P4000 | 2080S | A4000 | 4060 Ti | 5060 Ti |
  |---|---|---|---|---|---|
  | **ours** | 0.67 | 0.77 | 0.69 | 0.78 | **0.92** |
  | **authors'** | 0.83 | 0.89 | 0.87 | 0.89 | **1.35** |

  CRC's benefit shrinks on Blackwell (8% faster, against 22–33% on older GPUs), but it doesn't turn into a loss.
- **The 4060 Ti question** ("why does CRC fail on Blackwell but not on the 4060 Ti, both with 32 MB of L2?"): the L2 size is the same, but the machine code isn't. On the 4060 Ti the authors' loop is unrolled.
- **The paper's speedup over cuSPARSE on Blackwell** (CF 2, N = 512, 20 matrices): the authors' kernel reaches 0.94×, while the same configuration in our code reaches 1.14×. That puts Blackwell back in the older GPUs' range (1.09–1.25×).

**Figure:** `fig/codegen_crc_vs_naive.png`

**Speaker note:** "Reproducing on new hardware with the original binary measures the compiler as much as the algorithm. That's a lesson for anyone re-running old GPU papers."

---

## Slide 6 (backup): How we tested

- **Tool:** `tools/legacy_ablation.cu` copies the authors' kernels and changes one thing at a time; `legacy_kernels.cuh` stays verbatim. Each version is timed against ours on the same matrix and B, and its output is compared.
- **5060 Ti:** 8 matrices (web-Google, roadNet-CA, cora, email-EuAll, amazon0601, cit-Patents, wiki-Talk, com-Youtube), N ∈ {16, 32, 64, 128, 512}, median of 30 runs.
- **4060 Ti:** the same tool compiled for sm_89 on a 4060 Ti node (D-182).
- **Machine code:** `cuobjdump -sass` on the same `bench_gpu` binary for every architecture.
- **Counters:** the first campaign's Nsight Compute run (X6, 18 matrices).

## Caveats to say out loud

- CF 4 and CF 8 have the same loop structure but were not measured.
- We used CUDA 12.9 only. With it, the authors' loop is unrolled for Pascal through Ada, so the paper's architectures are not affected under this compiler. We did not test the paper's original nvcc.
- The largest gaps are on skewed graphs (wiki-Talk and com-Youtube 4.2× at N = 16, CF 1), where one warp walks thousands of nonzeros and pays a full latency per nonzero.
