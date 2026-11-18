## Context from later ARC runs (Nov 11–16)

Hand-written; `analyze.py` appends this file to SUMMARY.md, so it survives regeneration. These runs are not part of the data above. Each note says which items above it changes or explains.

- **CPU rows above already use the `+pk4` default (D-180).**
  - Y7 and Y8 are the re-runs after short-row packing became the default (jobs 337606/7, commit 815b54f).
  - Every run also times the old path as `+pk0`. Packing is 12–16% faster at N = 16 / 32 and unchanged above.
  - Our best ÷ MKL by N, 16 … 512: 1.10, 0.91, 0.72, 0.73, 0.75, 0.76.

- **Why our kernel beats the authors' at the same settings (D-181; `results/raw/D181`, 5060 Ti, 8 matrices).**
  - This explains the "ours / authors, same cfg" column of T1 and F4. Both are empty here because nov2026 did not run the legacy kernels; the first campaign's X1 measured 1.2–1.76×.
  - The gap is three lines in the authors' source that stop nvcc from overlapping B loads, not a better algorithm on our side:
    - a two-exit loop bound;
    - the last column block always sent to the checked path;
    - a bounds branch per nonzero.
  - Fixing them in a copy of their kernel (outputs bit-identical to ours) takes authors ÷ ours as follows:
    - CF 1: 1.80 → 1.08.
    - CF 2: 0.96–0.97 at N ≥ 64, and 0.90 / 0.92 at N = 16 / 32.
  - Slides: `report/slides/codegen_gap.md`.

- **The authors' kernel only falls behind on Blackwell (D-182; `results/raw/D181_4060ti`, SASS of the same binary on all five GPUs, X13).**
  - nvcc 12.9 unrolls their loop for sm_61–sm_89, with 68 B loads in SASS, but not for sm_120, with 8.
  - On the same binary over 20 matrices, authors ÷ ours is 0.82–1.00 on Pascal through Ada. On the 5060 Ti it is 2.05 / 1.98 (CF 1 / CF 2) at N = 16 and 1.47 / 1.21 at N = 512.
  - On the 4060 Ti the three fixes are no-ops (0.91–0.95).
  - Consequences for the items above:
    - "CRC fails on Blackwell" is a code-generation effect. Authors' CRC ÷ naive is 1.35 on the 5060 Ti; ours is 0.92. F5 uses our CRC, so it is unaffected.
    - The authors' CF 2 vs cuSPARSE on the 5060 Ti is 0.94×, against 1.14× for our kernel at the same settings. A failed reproduction of the paper's speedup on this GPU is mostly this compiler effect.
    - T2's large-L2 explanation is withdrawn: the 4060 Ti has the same 32 MB L2 and shows no gap.
    - F21's caption (cross-generation, skipped here) should mention code generation.

- **CPU ceilings on the EPYC 9115 (D-183; `results/raw/STREAM`, job 342269).**
  - STREAM-style triad is 125 GB/s at 16 threads. FMA peak is 3.62 TFLOP/s fp32 and 1.83 TFLOP/s fp64. One core gets 48 GB/s.
  - Bandwidth is capped per CCD at about 63 GB/s: with `OMP_PROC_BIND=close`, 2–8 threads share one CCD and stay at 66–73 GB/s.
  - **This changes how F9 reads.** The Y8 runs use close binding. Their speedup curve flattens from 4 to 8 threads, then jumps from 8 to 16 when the second CCD's link comes in. Geomean speedup at N = 512: 1.91, 3.05, 3.85, 6.35 at 2, 4, 8, 16 threads. At N = 128: 1.93, 3.28, 4.37, 7.14.
  - So F9's Amdahl serial fractions (0.03–0.19) mostly measure the CCD bandwidth step, not serial code. Fitting Amdahl's law to a bandwidth-bound curve misattributes the loss.
  - **The CPU roofline** (`report/slides/fig/cpu_roofline.png`, Y7, 523 (matrix, N) with working set > 32 MB L3) gives this geomean share of the attainable roof at N = 16 … 512:

    | kernel | 16 | 32 | 64 | 128 | 256 | 512 |
    |---|---|---|---|---|---|---|
    | ours | 0.61 | 0.43 | 0.34 | 0.27 | 0.27 | 0.27 |
    | MKL | 0.74 | 0.37 | 0.24 | 0.20 | 0.20 | 0.21 |

    The roof uses compulsory traffic.
  - Effective bandwidth falls from 77 to 34 GB/s (ours) and from 92 to 26 GB/s (MKL). Real traffic is about 4× compulsory, so the large-N limit is reuse of B, not DRAM bandwidth or FMA throughput.
  - This frames F8: the GPU has 448 ÷ 125 ≈ 3.6× the CPU's bandwidth, and it is 4.8× faster at N = 512.

- **Still not run with the final kernels:**
  - F18, F19, F21, F25, F27 and F28 (skipped above). Only the X-campaign versions exist.
  - MKL has only been profiled with counters. We have not recorded which MKL routine runs or where its time goes (`perf record`, `MKL_VERBOSE`).
