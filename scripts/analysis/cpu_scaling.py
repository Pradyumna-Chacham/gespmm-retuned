"""F9 (course-required CPU strong scaling) from C4 (D-201): close vs spread binding, with the STREAM Triad bandwidth at
the same thread counts and the Amdahl fit on the spread run (CPU.md C4).

  .venv/bin/python scripts/analysis/cpu_scaling.py   -> results/analysis_cpu/figures/F9_final.{png,pdf,csv}, F9_final.md

Speedup = time of `serial` at 1 thread ÷ time of the variant at p threads, geomean over every (matrix, N) cell of the
12-matrix scaling set (6 N each) in the same run. STREAM is the Triad best of results/raw/STREAM_<node> averaged over
the 7 EPYC 9115 nodes, normalised to 1 thread, so both are "× over one thread" on one axis.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ana import stats  # noqa: E402
from ana.plots import FigureWriter, OURS, PAPER, INK2, plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "results", "raw")
OUT = os.path.join(REPO, "results", "analysis_cpu")
VARIANT = "omp:dynamic:64"


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def read(exp: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(RAW, exp, "cpu_*.csv"))])
    return d[(d.status == "ok") & (d.correct == 1)]


def speedups(d: pd.DataFrame, variant: str) -> pd.DataFrame:
    t1 = d[(d.variant == "serial") & (d.threads == 1)].set_index(["matrix", "N"]).time_ms_med
    v = d[d.variant == variant].copy()
    v["speedup"] = [t1.get((m, n), np.nan) / t for m, n, t in zip(v.matrix, v.N, v.time_ms_med)]
    return v.groupby("threads").speedup.apply(gmean)


def amdahl(p, s):
    """speedup with serial fraction s (stats.amdahl_fit returns s)"""
    return 1 / (s + (1 - s) / np.asarray(p, float))


def main() -> None:
    rows = []
    for exp, bind in (("CFSc", "close"), ("CFSs", "spread")):  # final code (CPU final campaign); C4c / C4s were pre-final
        d = read(exp)
        for var in (VARIANT, "merge", "mkl"):
            s = speedups(d, var)
            rows += [{"series": f"{var}, {bind}", "variant": var, "bind": bind, "threads": int(p), "speedup": v}
                     for p, v in s.items()]
    st = pd.concat([pd.read_csv(f).assign(node=os.path.basename(os.path.dirname(f)))
                    for f in glob.glob(os.path.join(RAW, "STREAM_c*", "stream.csv"))])
    tri = st[st.kernel == "triad"].groupby(["bind", "threads"]).best.mean()
    for bind in ("close", "spread"):
        b1 = tri[(bind, 1)]
        rows += [{"series": f"STREAM Triad, {bind}", "variant": "stream", "bind": bind, "threads": int(p),
                  "speedup": tri[(bind, p)] / b1, "gbps": tri[(bind, p)]} for p in sorted(tri[bind].index)]
    d = pd.DataFrame(rows)
    sp = d[(d.variant == VARIANT) & (d.bind == "spread")].sort_values("threads")
    f_sp = stats.amdahl_fit(sp.threads, sp.speedup / sp.speedup.iloc[0])
    cl = d[(d.variant == VARIANT) & (d.bind == "close")].sort_values("threads")
    f_cl = stats.amdahl_fit(cl.threads, cl.speedup / cl.speedup.iloc[0])

    fw = FigureWriter(OUT)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    p = np.array([1, 2, 4, 8, 12, 16])
    ax.plot(p, p, color=INK2, ls="--", lw=1, label="ideal")
    for bind, ls, mfc in (("spread", "-", OURS), ("close", ":", "white")):
        s = d[(d.variant == VARIANT) & (d.bind == bind)].sort_values("threads")
        ax.plot(s.threads, s.speedup, ls=ls, marker="o", color=OURS, mfc=mfc, label=f"ours ({VARIANT}), {bind}")
        m = d[(d.variant == "mkl") & (d.bind == bind)].sort_values("threads")
        ax.plot(m.threads, m.speedup, ls=ls, marker="s", color=PAPER, mfc=PAPER if bind == "spread" else "white",
                ms=4, lw=1.4, label=f"MKL, {bind}")
        b = d[(d.variant == "stream") & (d.bind == bind)].sort_values("threads")
        ax.plot(b.threads, b.speedup, ls=ls, marker="^", color=INK2, mfc=INK2 if bind == "spread" else "white",
                ms=4, lw=1.2, label=f"STREAM Triad, {bind}")
    pf = np.linspace(1, 16, 60)
    ax.plot(pf, sp.speedup.iloc[0] * amdahl(pf, f_sp), color=OURS, lw=0.8, alpha=0.6,
            label=f"Amdahl fit (spread), serial {100 * f_sp:.1f} %")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    t = [1, 2, 4, 8, 16]
    ax.set_xticks(t, [str(x) for x in t])
    ax.set_yticks(t, [str(x) for x in t])
    ax.minorticks_off()
    ax.set_xlabel("threads")
    ax.set_ylabel("× over one thread (geomean)")
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=0.8)
    fw.save(fig, "F9_final", d)
    md = [f"# F9 (CFSc / CFSs, final code; D-201)", "",
          f"- Amdahl fit, `{VARIANT}` normalised to its 1-thread run: spread serial fraction {100 * f_sp:.2f} %, "
          f"close {100 * f_cl:.2f} %",
          "", d.pivot_table(index="threads", columns="series", values="speedup").round(3).to_markdown(), ""]
    open(os.path.join(OUT, "F9_final.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
