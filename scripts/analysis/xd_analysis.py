#!/usr/bin/env python3
"""XD (D-221 test D): is the FP32 FMA microbenchmark valid, and what is each GPU's compute roof?

Reads results/raw/XD/fma_*.csv (scripts/slurm/xd_fma.sbatch) and results/raw/XE_*/fma.csv (the XE job runs the same tool).
Row: device,sms,clock_mhz_measured,tflops_measured,tflops_theoretical (theoretical = SMs x lanes x 2 x measured clock).
Pre-registered D1: valid if measured >= 0.80 x theoretical; the site's roofline then uses the measured number as the GPU
compute roof. If not, report and draw no roof.

  python scripts/analysis/xd_analysis.py [results/raw]
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
files = sorted(glob.glob(os.path.join(RAW, "XD", "fma_*.csv")) + glob.glob(os.path.join(RAW, "XE_*", "fma.csv")))
rows = []
for f in files:
    try:
        d = pd.read_csv(f)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        print(f"warning: unreadable {f}")
        continue
    for _, r in d.iterrows():
        rows.append({"source": os.path.relpath(f, RAW), **r.to_dict()})
if not rows:
    print(f"D1: no data under {RAW}")
    sys.exit(1)
t = pd.DataFrame(rows)
t["ratio"] = t["tflops_measured"] / t["tflops_theoretical"]
t["valid"] = t["ratio"] >= 0.80
print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
xd = t[t["source"].str.startswith("XD")]
head = xd if len(xd) else t
ok = bool(head["valid"].all())
per = "; ".join(f"{r.device} {r.tflops_measured:.2f}/{r.tflops_theoretical:.2f} TFLOPS = {r.ratio:.2f}" for r in head.itertuples())
print(f"D1: {'VALID' if ok else 'NOT VALID'} (measured >= 0.80 x theoretical: {per})"
      + ("; use the measured number as the compute roof" if ok else "; draw no roof"))
if len(xd) and len(t) > len(xd):
    print("other GPUs (XE jobs): " + "; ".join(f"{r.device} {r.ratio:.2f}" for r in t[~t['source'].str.startswith('XD')].itertuples()))
