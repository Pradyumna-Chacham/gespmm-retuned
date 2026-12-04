"""Generate report/paper/numbers.tex: every measured number the report quotes, one named value each.

    .venv/bin/python scripts/analysis/make_numbers.py

The paper uses \\R{Name} (defined in report/paper/main.tex); a name not defined here prints as a red TBD(Name),
so missing or stale values are visible in the PDF. Each source below is one function returning {name: text}.
Add a function per result as the sprint produces it (docs/review/REPORT.md, rule 1). Names may contain digits
and hyphens (they are looked up with \\csname).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "report", "paper", "numbers.tex")


def raw(*parts):
    return os.path.join(ROOT, "results", "raw", *parts)


def stream():
    """D-183: CPU ceilings on the EPYC 9115 (results/raw/STREAM)."""
    s = pd.read_csv(raw("STREAM", "stream.csv"))
    c = s[s.bind == "close"].set_index(["threads", "kernel"])["best"]
    return {
        "StreamTriad": f"{c[(16, 'triad')]:.0f}",
        "StreamTriadOneCore": f"{c[(1, 'triad')]:.0f}",
        "FmaPeakFp32": f"{c[(16, 'fma_fp32')] / 1000:.2f}",
        "FmaPeakFp64": f"{c[(16, 'fma_fp64')] / 1000:.2f}",
        "CpuRidge": f"{c[(16, 'fma_fp32')] / c[(16, 'triad')]:.0f}",
    }


def replicas_x12():
    """R0: between-run vs within-run noise from the X12 replicas (old X1 kernels, 3 nodes)."""
    fr = []
    for r in ("X12_r1", "X12_r2", "X12_r3"):
        for f in glob.glob(raw(r, "gpu_*.csv")):
            d = pd.read_csv(f, low_memory=False)
            d["rep"] = r
            fr.append(d)
    d = pd.concat(fr)
    d = d[(d.status == "ok") & (d.timing_mode == "warm")]
    t = d.groupby(["matrix", "N", "variant"]).agg(n=("rep", "nunique"), mean=("time_ms_med", "mean"),
                                                   std=("time_ms_med", "std"), wcv=("time_ms_cv", "median"))
    t = t[t.n == 3]
    bcv = t["std"] / t["mean"]
    return {
        "ReplicaCells": f"{len(t):,}",
        "ReplicaMatrices": f"{d.matrix.nunique()}",
        "BetweenRunCVMedian": f"{100 * bcv.median():.2f}",
        "BetweenRunCVPninety": f"{100 * bcv.quantile(0.9):.2f}",
        "WithinRunCVMedian": f"{100 * t.wcv.median():.3f}",
        "BetweenRunAboveOnePct": f"{100 * (bcv > 0.01).mean():.0f}",
        "BetweenOverWithin": f"{bcv.median() / t.wcv.median():.0f}",
    }


def campaign_nov2026():
    """Coverage of the nov2026 GPU search (Y2)."""
    d = pd.concat(pd.read_csv(f, usecols=["matrix", "status"], low_memory=False) for f in glob.glob(raw("Y2", "gpu_*.csv")))
    return {"NumMatrices": f"{d.matrix.nunique()}"}


def gpu_bandwidth():
    """D-187: measured GPU DRAM roofs (results/raw/G5), footprints >= 4x L2."""
    out = {}
    for part, key in (("rtx5060ti16g", "Fivek"), ("rtx4060ti16g", "Fourk"), ("rtx6000", "ProSix")):
        p = raw("G5", f"{part}.csv")
        if not os.path.exists(p):
            continue
        g = pd.read_csv(p)
        big = g[g.bytes_per_array >= 4 * g.l2_mb * 2**20]
        out[f"GpuRead{key}"] = f"{big[big.kernel == 'read'].best_gbps.max():.0f}"
        out[f"GpuTriad{key}"] = f"{big[big.kernel == 'triad'].best_gbps.max():.0f}"
    return out


def z1():
    """D-188 / D-189: same-run headline (results/analysis_z1/cells.csv from z1_analysis.py)."""
    p = os.path.join(ROOT, "results", "analysis_z1", "cells.csv")
    if not os.path.exists(p):
        return {}
    import numpy as np
    m = pd.read_csv(p)
    w = m[m.timing_mode == "warm"]
    g = lambda s, col: f"{np.exp(np.log(s.cus_best / s[col]).mean()):.2f}"
    held, real = w[w.split == "held-out"], w[w.family.isin(["snap", "gnn"])]
    cold = m[m.timing_mode == "cold"]
    return {
        "ZAutoAll": g(w, "auto"), "ZAutoHeld": g(held, "auto"), "ZAutoReal": g(real, "auto"),
        "ZSelHeld": g(held, "selector"), "ZRuleHeld": g(held, "rulebook"),
        "ZConfAll": g(w, "confirmed"), "ZConfReal": g(real, "confirmed"), "ZAutoCold": g(cold, "auto"),
        "ZCells": str(len(w)), "ZHeldCells": str(len(held)), "ZRealCells": str(len(real)),
    }


# ---------------------------------------------------------------------------------------------------------
# GPU sections (report/paper/sections/02-05, 08). Sources: results/analysis_final/<exp>/{cells.csv, SUMMARY.md},
# results/analysis_final/full/{figures,tables}, results/analysis_final/figures/F21_final.csv, results/raw/*.
# ---------------------------------------------------------------------------------------------------------
AF = os.path.join(ROOT, "results", "analysis_final")
HELD_TXT = os.path.join(ROOT, "results", "campaign", "final", "sel_train", "test_matrices.txt")
REPS = ("H1", "H2", "H3")  # replicas of the 5060 Ti headline (D-198); those with a cells.csv are used


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def f2(x, p=2):
    return f"{x:.{p}f}"


def cells(exp, mode="warm"):
    d = pd.read_csv(os.path.join(AF, exp, "cells.csv"))
    return d[d.timing_mode == mode] if mode else d


def summary_text(exp):
    return open(os.path.join(AF, exp, "SUMMARY.md")).read()


REAL = ("snap", "gnn")


def rep_names(prefix, fn, p=2):
    """Replica median and range of fn(cells_df) over the existing H1/H2/H3 (R1 rule): {prefix-median, prefix-range}."""
    vals = [fn(cells(h)) for h in REPS if os.path.exists(os.path.join(AF, h, "cells.csv"))]
    med, lo, hi = float(np.median(vals)), min(vals), max(vals)
    rng = f"{lo:.{p + 1}f}--{hi:.{p + 1}f}" if len(vals) > 1 else "one replica so far"  # one more digit: replicas agree closely
    return {f"{prefix}-median": f"{med:.{p}f}", f"{prefix}-range": rng}


def gpu_headline():
    """D-204 / D-198: same-run headline on the 5060 Ti, replica median and range over H1..H3 (D-184 R1)."""
    out = {}
    ratio = lambda d, c: gm(d.cus_best / d[c])  # noqa: E731
    out.update(rep_names("HeadAuto", lambda d: ratio(d, "auto")))
    out.update(rep_names("HeadHeld", lambda d: ratio(d[d.split == "held-out"], "auto")))
    out.update(rep_names("HeadReal", lambda d: ratio(d[d.family.isin(REAL)], "auto")))
    out.update(rep_names("HeadInSample", lambda d: ratio(d[d.split == "in-sample"], "auto")))
    out.update(rep_names("HeadSel", lambda d: ratio(d, "selector")))
    out.update(rep_names("HeadRule", lambda d: ratio(d, "rulebook")))
    out.update(rep_names("HeadPaper", lambda d: ratio(d, "paper")))
    out.update(rep_names("HeadMerge", lambda d: ratio(d, "auto") / ratio(d, "selector")))
    out.update(rep_names("HeadSelHeld", lambda d: ratio(d[d.split == "held-out"], "selector")))
    out.update(rep_names("HeadRuleHeld", lambda d: ratio(d[d.split == "held-out"], "rulebook")))
    out.update(rep_names("HeadPaperHeld", lambda d: ratio(d[d.split == "held-out"], "paper")))
    for c, k in (("selector", "Sel"), ("rulebook", "Rule"), ("paper", "Paper")):
        out.update(rep_names(f"HeadReal{k}", lambda d, c=c: ratio(d[d.family.isin(REAL)], c)))
    for fam, key in (("grid", "Grid"), ("snap", "Snap"), ("rmat", "Rmat")):
        out.update(rep_names(f"HeadFam{key}", lambda d, fam=fam: ratio(d[d.family == fam], "auto")))
    for n in (16, 32, 64, 128, 256, 512):
        out.update(rep_names(f"HeadN{n}", lambda d, n=n: ratio(d[d.N == n], "auto")))
    out["HeadReplicas"] = str(sum(os.path.exists(os.path.join(AF, h, "cells.csv")) for h in REPS))
    # first replica only: counts and timing modes
    w = cells("H1")
    out["HeadCells"] = str(len(w))
    out["HeadHeldCells"] = str((w.split == "held-out").sum())
    out["HeadWins"], out["HeadTies"], out["HeadLosses"] = (str((w.wtl_auto == k).sum()) for k in "WTL")
    out["HeadWinPct"] = f"{100 * (w.wtl_auto == 'W').mean():.0f}"
    out["HeadLossPct"] = f"{100 * (w.wtl_auto == 'L').mean():.0f}"
    allm = cells("H1", None)
    out["HeadCold"] = f2(np.median([gm((x := cells(h, "cold")).cus_best / x.auto) for h in REPS
                                    if os.path.exists(os.path.join(AF, h, "cells.csv"))]))
    out["HeadGraph"] = f2(gm((x := cells("H1", "graph")).cus_best / x.auto))
    piv = allm.pivot_table(index=["matrix", "N"], columns="timing_mode", values="wtl_auto", aggfunc="first").dropna()
    out["HeadColdFlip"] = f"{100 * (piv.warm != piv.cold).mean():.1f}"
    out["HeadColdOverWarm"] = f2(gm(allm[allm.timing_mode == "cold"].set_index(["matrix", "N"]).auto
                                    / allm[allm.timing_mode == "warm"].set_index(["matrix", "N"]).auto))
    # clocks and oracle gap: replica median of what the per-experiment SUMMARY.md reports
    def grab(pat, group=1):
        v = []
        for h in REPS:
            if os.path.exists(os.path.join(AF, h, "SUMMARY.md")):
                m = re.search(pat, summary_text(h))
                if m:
                    v.append(float(m.group(group)))
        return float(np.median(v))
    out["ThrottleRowPct"] = f2(grab(r"rows with a throttle flag: \d+ of \d+ \(([\d.]+)%"), 1)
    out["HeadNoFlag"] = f2(grab(r"cells with neither row flagged ([\d.]+)"))
    out["HeadClockNorm"] = f2(grab(r"clock-normalised bound[^:]*: ([\d.]+)"))
    out["OracleGap"] = f2(grab(r"drift-corrected oracle gap[^*]*\*\*([\d.]+)\*\*"))
    out["DriftControl"] = f2(grab(r"drift control[^:]*: ([\d.]+)"), 3)
    out["SearchHeadline"] = f2(grab(r"search headline[^:]*: ([\d.]+)"))
    # matrix set
    fam = w.groupby("family").matrix.nunique()
    out["NumSnap"], out["NumGnn"] = str(fam["snap"]), str(fam["gnn"])
    out["NumGrid"], out["NumRmat"] = str(fam["grid"]), str(fam["rmat"])
    out["NumEr"], out["NumSize"] = str(fam["paper_er"]), str(fam["size"])
    out["NumHeldOut"] = str(w[w.split == "held-out"].matrix.nunique())
    out["NumReal"] = str(fam["snap"] + fam["gnn"])
    out["NumSynthetic"] = str(fam["grid"] + fam["rmat"] + fam["paper_er"] + fam["size"])
    return out


def gpu_cross_generation():
    """D-204: auto and the paper configuration vs best cuSPARSE on six GPUs (F21_final.csv); RTX PRO 6000 tie (HP27/HP59)."""
    d = pd.read_csv(os.path.join(AF, "figures", "F21_final.csv"))
    key = {"P4000": "P4000", "2080 Super": "2080S", "A4000": "A4000", "4060 Ti": "4060", "5060 Ti": "5060", "PRO 6000": "Pro6000"}
    out = {}
    for _, r in d.iterrows():
        k = key[r.gpu]
        s = {"auto, all matrices": "Auto", "auto, real graphs": "AutoReal", "paper config, all matrices": "Paper"}[r.series]
        out[f"Xgen{k}{s}"] = f2(r.speedup)
        if s == "Auto":
            out[f"Xgen{k}AutoLo"], out[f"Xgen{k}AutoHi"] = f2(r.ci_lo), f2(r.ci_hi)
    # 2080 Super: by N
    x = cells("X2080")
    byn = {n: gm(g.cus_best / g.auto) for n, g in x.groupby("N")}
    out["Xgen2080SN16"], out["Xgen2080SN512"] = f2(byn[16]), f2(byn[512])
    out["Xgen2080SLossN"] = str(sum(v < 1 for n, v in byn.items() if n >= 32))
    # RTX PRO 6000: two nodes, policies, per-cell best of four, power cap, warm-cold flips
    for exp, k in (("HP27", "27"), ("HP59", "59")):
        c = cells(exp)
        out[f"ProAuto{k}"] = f2(gm(c.cus_best / c.auto))
        out[f"ProHeld{k}"] = f2(gm(c[c.split == "held-out"].cus_best / c[c.split == "held-out"].auto))
        out[f"ProWtl{k}"] = "/".join(str((c.wtl_auto == t).sum()) for t in "WTL")
        if exp == "HP27":
            out["ProSel"], out["ProRule"], out["ProPaper"] = (f2(gm(c.cus_best / c[v])) for v in ("selector", "rulebook", "paper"))
            best = c[["auto", "selector", "rulebook", "paper"]].min(axis=1)
            out["ProBestOfFour"] = f2(gm(c.cus_best / best))
            byn = {n: gm(g.cus_best / g.auto) for n, g in c.groupby("N")}
            out["ProAutoN16"], out["ProAutoN512"] = f2(byn[16]), f2(byn[512])
        a = cells(exp, None)
        piv = a.pivot_table(index=["matrix", "N"], columns="timing_mode", values="wtl_auto", aggfunc="first").dropna()
        out[f"ProColdFlip{k}"] = f"{100 * (piv.warm != piv.cold).mean():.0f}"
        m = re.search(r"rows with a throttle flag: \d+ of \d+ \(([\d.]+)%", summary_text(exp))
        out[f"ProThrottlePct{k}"] = f"{float(m.group(1)):.0f}"
    return out


def gpu_2080_retrain():
    """D-218: HS (job 355309, c22): the same-run headline on the RTX 2080 Super with a selector trained on that GPU's Z2S
    sweep (results/campaign/final/sel_train_2080, 5060 train split), against X2080 (the deployed 5060 Ti selector)."""
    out = {}
    if not os.path.exists(os.path.join(AF, "HS", "cells.csv")):
        return out
    c = cells("HS")
    h = c[c.split == "held-out"]
    out["HsAuto"], out["HsHeld"] = f2(gm(c.cus_best / c.auto)), f2(gm(h.cus_best / h.auto))
    out["HsSel"], out["HsPaper"] = f2(gm(c.cus_best / c.selector)), f2(gm(c.cus_best / c.paper))
    out["HsWtl"] = "/".join(str((c.wtl_auto == t).sum()) for t in "WTL")
    byn = {n: gm(g.cus_best / g.auto) for n, g in c.groupby("N")}
    out["HsN16"], out["HsN512"] = f2(byn[16]), f2(byn[512])
    out["HsLossN"] = str(sum(v < 0.99 for v in byn.values()))
    out["HsByNMin"], out["HsByNMax"] = f2(min(byn.values())), f2(max(byn.values()))
    x = cells("X2080")
    out["XtwentyEightyPaper"] = f2(gm(x.cus_best / x.paper))
    m = x.merge(c, on=["matrix", "N"], suffixes=("_x", "_h"))
    out["HsOverOld"] = f2(gm(m.auto_x / m.auto_h))  # old auto time over new auto time, cross-run
    out["HsDrift"] = f2(gm(m.cus_best_x / m.cus_best_h))  # cuSPARSE-best, X2080 over HS: the cross-run control
    return out


def gpu_pro6000_retrain():
    """D-220: HQ27 / HQ59 (jobs 353722 / 353723, c27 / c59): the same-run headline on the RTX PRO 6000 with a selector
    trained on that GPU's Z2P sweep (results/campaign/final/sel_train_pro6000, 5060 train split), against HP27 / HP59
    (the deployed 5060 Ti selector)."""
    out = {}
    if not all(os.path.exists(os.path.join(AF, e, "cells.csv")) for e in ("HQ27", "HQ59")):
        return out
    rng = lambda a, b: a if a == b else f"{min(a, b)}--{max(a, b)}"  # noqa: E731
    v = {}
    for k in ("27", "59"):
        c, old = cells(f"HQ{k}"), cells(f"HP{k}")
        h = c[c.split == "held-out"]
        v[k] = {"auto": f2(gm(c.cus_best / c.auto)), "held": f2(gm(h.cus_best / h.auto)),
                "wtl": "/".join(str((c.wtl_auto == t).sum()) for t in "WTL")}
        m = old.merge(c, on=["matrix", "N"], suffixes=("_x", "_h"))
        v[k]["drift"] = gm(m.cus_best_x / m.cus_best_h)  # cuSPARSE-best, old over new: the cross-run control
        v[k]["paper"] = gm(m.paper_x / m.paper_h)
        v[k]["over_old"] = f2(gm(m.auto_x / m.auto_h))
        out[f"HqAuto{k}"], out[f"HqHeld{k}"], out[f"HqWtl{k}"] = v[k]["auto"], v[k]["held"], v[k]["wtl"]
        out[f"HqOverOld{k}"] = v[k]["over_old"]
    out["HqAuto"] = rng(v["27"]["auto"], v["59"]["auto"])
    out["HqHeld"] = rng(v["27"]["held"], v["59"]["held"])
    out["HqDriftMax"] = f"{max(max(x['drift'], 1 / x['drift'], x['paper'], 1 / x['paper']) for x in v.values()):.3f}"
    c = cells("HQ27")
    byn = {n: gm(g.cus_best / g.auto) for n, g in c.groupby("N")}
    out["HqByNMin"], out["HqByNMax"] = f2(min(byn.values())), f2(max(byn.values()))
    out["HqCold"] = f2(gm((lambda a: a.cus_best / a.auto)(cells("HQ27", "cold"))))
    return out


def gpu_authors_codegen():
    """D-181 / D-182 / D-185: the authors' kernel vs ours at the same settings, load counts, one-line fixes."""
    out = {}
    exps = [("X13_p4000", "P4000"), ("X13_rtx2080super", "2080S"), ("X13_a4000", "A4000"),
            ("X13_rtx4060ti16g", "4060"), ("X1", "5060")]

    def pivot(e, mats=None):
        d = pd.concat(pd.read_csv(f, low_memory=False) for f in glob.glob(raw(e, "gpu_*.csv")))
        d = d[(d.status == "ok") & (d.timing_mode == "warm")]
        if mats is not None:
            d = d[d.matrix.isin(mats)]
        return d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
    mats = set(pivot("X13_rtx4060ti16g").index.get_level_values("matrix"))
    out["CgMatrices"] = str(len(mats))
    ours = {cf: f"crc_cf{cf}_rpb8_v1_ldg0_sw0" for cf in (1, 2, 4, 8)}
    leg = {1: "legacy1", 2: "legacy2", 4: "legacy3", 8: "legacy4"}  # legacy<m> = the authors' spmm_test<m> (D-185)
    older, older48 = [], []
    for e, k in exps:
        t = pivot(e, mats)
        for cf in (1, 2, 4, 8):
            for n in (16, 512):
                r = gm(t.xs(n, level="N")[leg[cf]] / t.xs(n, level="N")[ours[cf]])
                out[f"Cg{k}CF{cf}N{n}"] = f2(r)
                if k != "5060" and cf == 2:
                    older.append(r)
                if k != "5060" and cf in (4, 8):
                    older48.append(r)
        n = 512
        out[f"CrcAuth{k}"] = f2(gm(t.xs(n, level="N")["legacy1"] / t.xs(n, level="N")["legacy0"]))
        out[f"CrcOurs{k}"] = f2(gm(t.xs(n, level="N")[ours[1]] / t.xs(n, level="N")["naive_cf1_rpb8"]))
    out["CgOlderMin"], out["CgOlderMax"] = f2(min(older)), f2(max(older))
    out["CgOlderCF48Min"], out["CgOlderCF48Max"] = f2(min(older48)), f2(max(older48))  # D-216
    co = [float(out[f"CrcOurs{k}"]) for k in ("P4000", "2080S", "A4000", "4060")]
    out["CrcOursOldMin"], out["CrcOursOldMax"] = f2(min(co)), f2(max(co))
    # load instructions in SASS (cuobjdump) for the authors' kernels, sm_120 vs sm_89 (same source)
    def ldg(path, name):
        for line in open(path):
            if name in line:
                return int(re.search(r"LDG=(\d+)", line).group(1))
    for arch, p in (("Sm120", raw("D181", "sass_counts.txt")), ("Sm89", raw("D181_4060ti", "sass_counts.txt"))):
        out[f"LdgAuthors{arch}"] = str(ldg(p, "legacy::spmm_test1<"))
        out[f"LdgAuthorsCf2{arch}"] = str(ldg(p, "legacy::spmm_test2<"))
    out["LdgFixedSm120"] = str(ldg(raw("D181", "sass_counts.txt"), "abl::test1_r<true>"))
    out["LdgOursSm120"] = str(ldg(raw("D181", "sass_counts.txt"), "gespmm::kernels::crc<1, 1, 1, true, false, 32, float, false, 32>"))
    # D-185: CUDA 12.9 vs 13.0
    a, b = (open(raw("G8", v, "sass_counts.txt")).read() for v in ("cu129", "cu130"))
    keep = lambda t: sorted(l for l in t.splitlines() if "legacy::" in l or "abl::" in l)  # noqa: E731
    out["G8Sass"] = "identical" if keep(a) == keep(b) else "different"
    t = {v: pd.read_csv(raw("G8", v, "ablation.csv")).pivot_table(index=["matrix", "N"], columns="variant", values="ms_median")
         for v in ("cu129", "cu130")}
    rr = [gm(t["cu130"][c] / t["cu129"][c]) for c in t["cu129"].columns if c in t["cu130"].columns and not c.startswith("O")]
    rr = [r for r in rr if np.isfinite(r)]
    out["G8TimeMin"], out["G8TimeMax"] = f2(min(rr)), f2(max(rr))
    # D-181: one change at a time on the 5060 Ti (8 matrices)
    d = pd.read_csv(raw("D181", "ablation.csv"))
    p = d.pivot_table(index=["matrix", "N"], columns="variant", values="ms_median")
    r = lambda v, cf, n: gm(p.xs(n, level="N")[v] / p.xs(n, level="N")[f"O{cf}"])  # noqa: E731
    for n in (16, 512):
        out[f"AblL1N{n}"], out[f"AblL1TripN{n}"] = f2(r("L1", 1, n)), f2(r("L1_trip", 1, n))
        out[f"AblL2N{n}"], out[f"AblL2TripN{n}"] = f2(r("L2", 2, n)), f2(r("L2_trip", 2, n))
        out[f"AblL2FullN{n}"] = f2(r("L2_trip_full", 2, n))
        out[f"AblL2UnswitchN{n}"] = f2(r("L2_trip_full_unswitch", 2, n))
    out["AblMatrices"] = str(p.index.get_level_values("matrix").nunique())
    return out


def gpu_repro_first_campaign():
    """First campaign (T7, X13 runs, 18 shared matrices, N = 512): the authors' CF 2 kernel vs best cuSPARSE on five GPUs."""
    t = pd.read_csv(os.path.join(ROOT, "results", "analysis", "tables", "T7_cross_generation.csv")).set_index("gpu")
    old = t.loc[["P4000", "2080 SUPER", "A4000", "4060 Ti"], "authors_cf2_vs_cusparse"]
    return {"ReproOlderMin": f2(old.min()), "ReproOlderMax": f2(old.max()),
            "Repro5060": f2(t.loc["5060 Ti", "authors_cf2_vs_cusparse"]), "ReproMatrices": str(int(t.matrices.iloc[0]))}


def gpu_t1():
    """T1 (results/analysis_final/full/tables/T1_speedups.csv): tuned and authors' CF 2 vs best cuSPARSE, with 95 % CIs."""
    t = pd.read_csv(os.path.join(AF, "full", "tables", "T1_speedups.csv")).set_index("N")
    num = lambda s: [float(x) for x in re.findall(r"[\d.]+", s.replace("×", ""))[:3]]  # noqa: E731
    out = {}
    for n in (16, 512):
        for col, k in (("tuned / cuSPARSE-best", "TunedVsCus"), ("authors CF2 / cuSPARSE-best", "AuthorsVsCus"),
                       ("ours / authors, same cfg", "OursVsAuthors")):
            v = num(t.loc[n, col])
            out[f"{k}-N{n}"], out[f"{k}Lo-N{n}"], out[f"{k}Hi-N{n}"] = f2(v[0]), f2(v[1]), f2(v[2])
    return out


def gpu_balance():
    """F30 / F24b (D-159, D-176): merge path vs best row split by skew; per-SM tails."""
    d = pd.read_csv(os.path.join(AF, "full", "figures", "F30_decomp.csv"))
    out = {}
    for n, g in d.groupby("N"):
        hi, lo = g[g["cov"] >= 2], g[g["cov"] < 1]
        out[f"MergeHi-N{int(n)}"], out[f"MergeLo-N{int(n)}"] = f2(gm(hi.sp_merge_vs_row)), f2(gm(lo.sp_merge_vs_row))
        out[f"MergeHiWins-N{int(n)}"] = str(int((hi.sp_merge_vs_row > 1).sum()))
        out[f"MergeHiCount-N{int(n)}"] = str(hi.matrix.nunique())
    m = re.search(r"binning gets a median ([\d.]+) of merge", open(os.path.join(AF, "full", "SUMMARY.md")).read())
    out["BinShare"] = f2(float(m.group(1)))
    t = pd.read_csv(os.path.join(AF, "full", "figures", "F24b_row_vs_merge_timelines.csv"))
    w = t[(t.matrix == "wiki-Talk") & (t.N == 128)].iloc[0]
    out["TlWikiRow"], out["TlWikiMerge"] = f"{w.makespan_row / 1000:.1f}", f"{w.makespan_merge / 1000:.1f}"
    out["TlWikiTailRow"], out["TlWikiTailMerge"] = f"{100 * w.tail_row:.0f}", f"{100 * w.tail_merge:.0f}"
    out["TlWikiFix"] = f"{100 * w.fix_share:.1f}"
    return out


def gpu_negative_and_micro():
    """O2 (D-195), F25, F23, F14, F18, F28, F27: the smaller GPU results."""
    out = {}
    o = pd.read_csv(os.path.join(ROOT, "results", "analysis_o2", "cells.csv"))
    o = o[o.N >= 64]
    for k in (1, 2, 3):
        out[f"O2Auto{k}"] = f2(gm(o[f"auto_gain_{k}"]), 3)
    f = pd.read_csv(os.path.join(AF, "full", "figures", "F25_locality.csv"))
    for order, k in (("rcm", "Rcm"), ("degree", "Deg"), ("random", "Rand")):
        for impl, s in (("ours, tuned", "Ours"), ("best cuSPARSE", "Cus")):
            out[f"F25{k}{s}"] = f2(gm(f[(f.order == order) & (f.impl == impl)].speedup))
    out["F25Graphs"] = str(f.base.nunique())
    t = pd.read_csv(os.path.join(AF, "full", "figures", "F23_traffic_model.csv"))
    out["DramFit"] = f2(gm(t[t.slice_over_l2 <= 1].dram_over_compulsory))
    out["DramNoFit"] = f2(gm(t[t.slice_over_l2 > 1].dram_over_compulsory))
    r = pd.read_csv(os.path.join(AF, "full", "figures", "F14_roofline.csv"))
    bw = r.dram_bytes / (r.time_ms * 1e6)
    out["RoofAI"], out["RoofMaxBW"], out["RoofMedBW"] = f2(r.ai.median()), f"{bw.max():.0f}", f"{bw.median():.0f}"
    c = pd.read_csv(os.path.join(AF, "full", "figures", "F18_l2_cliff.csv"))
    out["L2ColdFit"] = f2(gm(c[c.b_over_l2 < 1].cold_over_warm))
    out["L2ColdBig"] = f2(gm(c[c.b_over_l2 > 4].cold_over_warm))
    s = pd.read_csv(os.path.join(AF, "full", "figures", "F28_sm_scaling.csv"))
    sc = {}
    for role, g in s.groupby("role"):
        sc[role] = gm(g[g.sms == 36].speedup)
    out["SmScaleOurs"], out["SmScaleCus"] = f2(sc["ours, best"]), f2(sc["cuSPARSE"])
    pv = s.pivot_table(index=["matrix", "N", "sms"], columns="role", values="time_ms_med")
    for k in (8, 36):
        q = pv.xs(k, level="sms")
        out[f"SmVsCus{k}"] = f2(gm(q["cuSPARSE"] / q["ours, best"]))
    for prec in ("fp16", "bf16"):
        d = pd.read_csv(os.path.join(AF, "full", "figures", f"F27_{prec}.csv"))
        d = d[d.N == 512]
        k = prec.capitalize()
        out[f"F27{k}Ours"], out[f"F27{k}Cus"], out[f"F27{k}VsCus"] = (f2(gm(d[c])) for c in ("ours_16_vs_32", "cs_16_vs_32", "ours_vs_cs_16"))
    return out


def gpu_bf16_headline():
    """D-204: same-run bf16 headline (H<r>b): auto_bf16 and auto_v1_bf16 vs best cuSPARSE bf16; vs fp32 auto in H<r>
    (cross-run). Median over the replicas present (H1b..H3b), and the range of Bf16Auto."""
    def one(r):
        fs = glob.glob(raw(f"{r}b", "gpu_*.csv"))
        if not fs or not os.path.exists(os.path.join(AF, r, "cells.csv")):
            return None
        d = pd.concat(pd.read_csv(f, low_memory=False) for f in fs)
        d = d[(d.status == "ok") & (d.timing_mode == "warm")]
        p = d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
        cus = p[[c for c in p.columns if c.startswith("cusparse_bf16")]].min(axis=1)
        held = set(open(HELD_TXT).read().split())
        idx = p.index.get_level_values("matrix")
        hi = p.index.get_level_values("N") >= 128
        o = {"Bf16Cells": int(p.auto_bf16.notna().sum())}
        for v, k in (("auto_bf16", "Auto"), ("auto_v1_bf16", "AutoV1")):
            q = cus / p[v]
            o[f"Bf16{k}"], o[f"Bf16{k}Hi"] = gm(q), gm(q[hi])
            if k == "Auto":
                o["Bf16AutoHeld"] = gm(q[idx.isin(held)])
        o["Bf16Vec"], o["Bf16VecHi"] = (gm((p.auto_v1_bf16 / p.auto_bf16)[m]) for m in (slice(None), hi))
        h = cells(r).set_index(["matrix", "N"]).auto
        jj = (h / p.auto_bf16).dropna()
        o["Bf16VsFp32"], o["Bf16VsFp32Hi"] = gm(jj), gm(jj[jj.index.get_level_values("N") >= 128])
        return o
    reps = [o for o in (one(r) for r in REPS) if o]
    out = {k: (str(int(np.median([o[k] for o in reps]))) if k == "Bf16Cells" else f2(float(np.median([o[k] for o in reps]))))
           for k in reps[0]}
    v = [o["Bf16Auto"] for o in reps]
    out["Bf16AutoRange"] = f"{min(v):.2f}--{max(v):.2f}" if len(v) > 1 else "one replica so far"
    out["Bf16Replicas"] = str(len(reps))
    return out

def gpu_external():
    """D-192 (G11) and D-190 (G10): dgSPARSE / Sputnik and column-major cuSPARSE, 5060 Ti, pre-freeze kernels (v1.9)."""
    g = pd.read_csv(os.path.join(ROOT, "results", "analysis_g11", "cells.csv"))
    out = {}
    for sel, k in ((g, ""), (g[g.real], "Real")):
        out[f"G11Dg{k}"] = f2(gm(sel.vs_dg))
        out[f"G11Sp{k}"] = f2(gm(sel.vs_sp.dropna()))
        out[f"G11Best{k}"] = f2(gm(sel.vs_ext))
    out["G11BestN32"] = f2(gm(g[g.N == 32].vs_ext))
    out["G11Cells"] = str(len(g))
    t = open(os.path.join(ROOT, "results", "analysis_g10", "SUMMARY.md")).read()
    m = re.search(r"\| all \| \d+ \| ([\d.]+) \| (\d+)/(\d+)/(\d+) \|", t)
    out["ColMajorSlow"] = f2(float(m.group(1)), 1)
    out["ColMajorWins"] = m.group(2)
    return out


def gpu_end_to_end():
    """D-204 (G9F): 2-layer GCN against DGL, PyG and torch.sparse, three GPUs."""
    c = pd.read_csv(os.path.join(AF, "G9F", "cells.csv"))
    out = {"G9Cells": str(len(c))}
    out["G9Epoch"], out["G9EpochMin"] = f2(gm(c.epoch_ours_auto_vs_best)), f2(c.epoch_ours_auto_vs_best.min())
    out["G9EpochSlower"] = str(int((c.epoch_ours_auto_vs_best < 1).sum()))
    out["G9EpochReal"] = f2(gm(c[c.real].epoch_ours_auto_vs_best))
    out["G9Agg"] = f2(gm(c.agg_ours_auto_vs_best))
    out["G9AggReal"] = f2(gm(c[c.real].agg_ours_auto_vs_best))
    rr = c[c.real]
    out["G9AggSlower"], out["G9AggRealCells"] = str(int((rr.agg_ours_auto_vs_best < 1).sum())), str(len(rr))
    out["G9AggMin"] = f2(c.agg_ours_auto_vs_best.min())
    for g, k in (("4060ti", "4060"), ("5060ti", "5060"), ("rtx6000", "Pro")):
        out[f"G9Epoch{k}"] = f2(gm(c[c.gpu == g].epoch_ours_auto_vs_best))
    for col, k in (("torch_sparse", "Torch"), ("dgl", "Dgl"), ("pyg_sparse", "Pyg")):
        out[f"G9Vs{k}"] = f2(gm(c[f"epoch_ours_auto_vs_{col}"].dropna()))
    out["G9Share"] = f"{100 * c.share_ours_auto.median():.0f}"
    return out


SEL = os.path.join(ROOT, "results", "analysis_sel")


def selector_eval():
    """D-205 (S1-S4): cross-validated oracle fraction, speed over cuSPARSE, transfer, online autotune, features
    (results/analysis_sel/*.csv, from scripts/analysis/sel_eval.py)."""
    out = {}
    rd = lambda f: pd.read_csv(os.path.join(SEL, f))  # noqa: E731
    pol = {"auto": "Auto", "selector": "Row", "rulebook": "Rule", "paper default": "Paper",
           "best single row-split": "Fixed", "best cuSPARSE": "Cus"}
    key = lambda s: next(v for k, v in pol.items() if k in s)  # noqa: E731
    c = rd("s1_cv_summary.csv")
    for _, r in c.iterrows():
        k = key(r.policy)
        t = r.protocol
        if t.startswith("A: family-grouped, all"):
            pre = "SelA"
        elif t.startswith("A: family-grouped, real"):
            pre = "SelARealq"
        elif t.startswith("B: official-style random"):
            pre = "SelB"
        else:
            pre = "SelBRealq"
        out[f"{pre}{k}"] = f2(r["mean"], 3)
        out[f"{pre}{k}Sd"] = f2(r.sd_over_repeats, 3)
        if k == "Auto":
            out[f"{pre}{k}Min"], out[f"{pre}{k}Max"] = f2(r["min"], 3), f2(r["max"], 3)
    o = rd("s1_official_vs_cv.csv")
    for _, r in o.iterrows():
        k = key(r.policy)
        out[f"SelOfficial{k}"] = f2(r.official_27, 3)
    out["SelOfficialSigma"] = f2((o.official_27.iloc[0] - o.B_mean.iloc[0]) / o.B_sd.iloc[0], 1)
    m = re.search(r"0\.828 \[([\d.]+), ([\d.]+)\]|: ([\d.]+) \[([\d.]+), ([\d.]+)\]",
                  open(os.path.join(SEL, "SUMMARY.md")).read().split("bootstrap 95% CI")[1])
    out["SelABootLo"], out["SelABootHi"] = m.group(1) or m.group(4), m.group(2) or m.group(5)
    fam = rd("s1_by_family_A.csv").set_index("family")
    out["SelAGrid"], out["SelASnap"] = f2(fam.auto["grid"], 3), f2(fam.auto["snap"], 3)
    sp = rd("s1_speedup_vs_cusparse.csv")
    for _, r in sp.iterrows():
        k = key(r.policy)
        out[f"SelSpeed{r.protocol}{k}"], out[f"SelSpeed{r.protocol}{k}Sd"] = f2(r["mean"], 3), f2(r.sd_over_repeats, 3)
    # S2: transfer of the train-split row-split selector (X13a searches, 20 matrices, older commit, row split only)
    t = rd("s2_transfer_summary.csv")
    t = t[(t.model == "train-split model") & (t.scope == "all 20 matrices")].set_index("gpu")
    for g, k in (("RTX 4060 Ti", "4060"), ("RTX A4000", "A4000"), ("Quadro P4000", "P4000"), ("RTX 2080 Super", "2080S")):
        out[f"SelXfer{k}"] = f2(t.q_selector[g], 3)
    out["SelXferRef5060"] = f2(t.q_selector_on_5060Ti_same_cells.iloc[0], 3)
    # S3: online autotune (6-config portfolio) against the selector, source X (select on Z2, charge FS)
    s3 = rd("s3_online_summary.csv")
    s3 = s3[s3.times == "X"]
    for prot, k in (("A", "A"), ("B", "B"), ("official", "Off")):
        q = s3[(s3.protocol == prot) & (s3["T"] == 800)].iloc[0]
        out[f"OnlineT800{k}"] = f2(q.online_over_auto, 3)
    a = s3[s3.protocol == "A"].sort_values("T")
    out["OnlineCrossT"] = str(int(a[a.online_over_auto > 1.0]["T"].max()))
    out["OnlineT6A"] = f2(a[a["T"] == 6].online_over_auto.iloc[0], 2)
    out["OnlineBeatsPct"] = f"{100 * a[a['T'] == 800].share_online_beats_auto.iloc[0]:.0f}"
    # S3b: hybrid(k) = time the selector's top k on the first k calls, keep the fastest (source X)
    h = rd("s3b_hybrid_totals_at_T.csv")
    h = h[h.times == "X"]
    for prot, k in (("A", "A"), ("B", "B"), ("official", "Off")):
        for pol, pk in (("hybrid4", "Hybrid"), ("hybrid3", "HybridThree")):
            q = h[(h.protocol == prot) & (h.policy == pol) & (h["T"] == 800)].iloc[0]
            out[f"{pk}T800{k}"], out[f"{pk}VsOnlineT800{k}"] = f2(q.ratio_vs_selector, 3), f2(q.ratio_vs_online6, 3)
    x = rd("s3b_hybrid_crossover.csv")
    x = x[(x.times == "X") & (x.policy == "hybrid4")].set_index("protocol")
    out["HybridCrossLo"] = str(int(x.first_T_below_selector.min()))
    out["HybridCrossHi"] = str(int(x.first_T_below_selector.max()))
    t = rd("s3b_hybrid_after_trial.csv")
    t = t[t.times == "X"].set_index(["protocol", "policy"]).oracle_fraction_after_trial
    out["HybridOracleA"], out["HybridOracleB"] = f2(t["A", "hybrid4"], 3), f2(t["B", "hybrid4"], 3)
    pm = []
    for f in glob.glob(raw("H1", "gpu_*.csv")):
        d = pd.read_csv(f, usecols=["variant", "preprocess_ms", "status", "timing_mode"], low_memory=False)
        pm.append(d[(d.variant == "auto") & (d.status == "ok") & (d.timing_mode == "warm")].preprocess_ms)
    pm = pd.concat(pm)
    out["SelChooseMs"], out["SelChooseMaxMs"] = f2(pm.median(), 2), f2(pm.max(), 1)
    # S4: permutation importance and the 3-feature model
    imp = rd("s4_permutation_importance.csv").set_index("feature")["drop_mean"]
    for f_, k in (("cov", "Cov"), ("log2_N", "LogN"), ("log2_M", "LogM"), ("frac_lt32", "Short"), ("log2_deg", "Deg")):
        out[f"Imp{k}"] = f2(imp[f_], 3)
    th = rd("s4_three_feature_model.csv")
    for _, r in th[th.policy.str.startswith("`auto`")].iterrows():
        k = "A" if r.protocol.startswith("A") else "B"
        out[f"Sel3Feat{k}"] = f2(r.three_features, 3)
        out[f"Sel3Drop{k}"] = f2(-r.paired_diff_mean, 3)
    return out


# ---------------------------------------------------------------------------------------------------------
# CPU sections (06-cpu and the CPU parts of 03, 04, 08): D-199..D-203 (C1-C4, P1), STREAM node check.
# ---------------------------------------------------------------------------------------------------------
def _cpu(exp):
    d = pd.concat(pd.read_csv(f, low_memory=False) for f in glob.glob(raw(exp, "cpu_*.csv")))
    return d[d.status == "ok"]


def _perf_per_multiply(df):
    """Per-multiply event counts: (count at K multiplies - count at K = 0) / K, keyed by (matrix, N, variant[, isa])."""
    keys = [c for c in ("isa", "matrix", "N", "variant") if c in df.columns]
    k = df[df.iters > 0].set_index(keys + ["event"])["count"]
    z = df[df.iters == 0].set_index(keys + ["event"])["count"]
    it = df[df.iters > 0].set_index(keys + ["event"])["iters"]
    return ((k - z) / it).dropna().unstack("event"), df[df.iters > 0].groupby(keys).nnz.first()


def cpu_stream_nodes():
    """D-183 / D-200: STREAM node check (7 nodes) and bindings."""
    rows = []
    for f in glob.glob(raw("STREAM_c*", "stream.csv")):
        d = pd.read_csv(f)
        rows.append(d[(d.threads == 16) & (d.kernel == "triad")].set_index("bind").best)
    t = pd.concat(rows, axis=1)
    out = {"StreamNodes": str(t.shape[1]), "StreamNodeMin": f"{t.values.min():.1f}", "StreamNodeMax": f"{t.values.max():.1f}"}
    c = pd.read_csv(raw("STREAM", "stream.csv"))
    g = lambda b, n: c[(c.bind == b) & (c.threads == n) & (c.kernel == "triad")].best.iloc[0]  # noqa: E731
    out["StreamClose2"], out["StreamClose8"] = f"{g('close', 2):.0f}", f"{g('close', 8):.0f}"
    out["StreamSpread4"], out["StreamSpread16"] = f"{g('spread', 4):.0f}", f"{g('spread', 16):.0f}"
    out["StreamPerCcd"] = f"{g('close', 8) / 1:.0f}"
    return out


def cpu_mkl_path():
    """D-199 (C1): MKL's dispatch branch, FP-width counters, forced instruction sets; D-200 (C3): MKL options."""
    out = {}
    meta = [json.loads(l) for f in glob.glob(raw("C2", "*.meta.jsonl")) for l in open(f)]
    out["MklBranch"] = str(sorted({m["mkl_auto_branch"] for m in meta})[0])
    pm, _ = _perf_per_multiply(pd.read_csv(raw("C1b", "perf.csv")))
    w = pm[["r0808:u", "r1008:u", "r2008:u"]].clip(lower=0)
    mk = w.xs("mkl", level="variant")
    out["C1Mkl128Share"] = f"{100 * (mk['r0808:u'] / mk.sum(axis=1)).min():.0f}"
    ours = w.xs("omp:dynamic:64", level="variant")
    out["C1Ours512Share"] = f"{100 * (ours['r2008:u'] / ours.sum(axis=1)).median():.0f}"
    t = {e: _cpu(e).set_index(["matrix", "N", "variant"]).time_ms_med for e in ("C1t_def", "C1t_512", "C1t_avx2")}
    mk_t = lambda e: t[e].xs("mkl", level="variant")  # noqa: E731
    out["C1Avx512Ratio"] = f2(gm(mk_t("C1t_512") / mk_t("C1t_def")), 3)
    out["C1Avx2Ratio"] = f2(gm(mk_t("C1t_avx2") / mk_t("C1t_def")), 3)
    out["C1Cells"] = str(len(mk_t("C1t_def")))
    for exp, k in (("C3", "Close"), ("C3s", "Spread")):
        d = _cpu(exp).pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med")
        rel = {c: gm(d["mkl"] / d[c]) for c in d.columns if c != "mkl"}
        nocol = [v for c, v in rel.items() if "col" not in c]
        out[f"C3Opt{k}Min"], out[f"C3Opt{k}Max"] = f2(min(nocol), 3), f2(max(nocol), 3)
        out[f"C3ColSlow{k}"] = f2(1 / rel["mkl+col"], 1)
        out[f"C3BestAll{k}"] = f2(gm(d["mkl"] / d.min(axis=1)), 3)
        if k == "Close":
            out["C3Cells"], out["C3Options"] = str(len(d)), str(d.shape[1] - 1)
            others = d.drop(columns=["mkl", "mkl+col", "mkl+col+ord"])
            out["C3Faster5Max"] = str(int(others.rdiv(d["mkl"], axis=0).gt(1.05).sum().max()))
    return out


def cpu_aocl():
    """D-203 (C2): AOCL-Sparse vs MKL on the 18-matrix profile set; the vendor bar is the per-cell best of the two."""
    d = pd.concat(pd.read_csv(f, low_memory=False) for f in glob.glob(raw("C2", "cpu_*.csv")))
    ok = d[d.status == "ok"].pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med")
    ok = ok.dropna()
    out = {"C2Cells": str(len(ok)), "C2AoclOverMkl": f2(gm(ok.mkl / ok.aocl), 2)}
    for n in (16, 32, 64, 128, 256, 512):
        q = ok.xs(n, level="N")
        out[f"C2AoclN{n}"] = f2(gm(q.mkl / q.aocl), 2)
        out[f"C2VendorN{n}"] = f2(gm(q.mkl / q[["mkl", "aocl"]].min(axis=1)), 2)
    out["C2AoclFaster"] = str(int((ok.mkl / ok.aocl > 1.05).sum()))
    out["C2AoclSlower"] = str(int((ok.mkl / ok.aocl < 1 / 1.05).sum()))
    pre = d[d.status == "ok"].assign(calls=lambda x: x.preprocess_ms / x.time_ms_med).groupby("variant").calls.median()
    out["C2AoclOptCalls"], out["C2MklOptCalls"] = f2(pre["aocl"], 1), f2(pre["mkl"], 2)
    bad = d[d.status == "wrong"].iloc[0]
    out["C2OverflowMN"] = f"{bad.M * bad.N / 1e9:.1f}"
    out["C2OverflowM"] = f"{bad.M / 1e6:.1f}"
    out["C2OverflowMatrix"] = bad.matrix
    out["C2Wrong"] = str(int((d.status == "wrong").sum()))
    return out


def cpu_scaling():
    """D-201 (C4, C11): strong scaling with close and spread binding, Amdahl on spread, clocks (F9_final.csv)."""
    f = pd.read_csv(os.path.join(ROOT, "results", "analysis_cpu", "figures", "F9_final.csv"))
    g = lambda v, b, n: f[(f.variant == v) & (f.bind == b) & (f.threads == n)].speedup.iloc[0]  # noqa: E731
    out = {}
    for n in (8, 16):
        for b, k in (("close", "Close"), ("spread", "Spread")):
            out[f"ScaleOmp{k}{n}"] = f2(g("omp:dynamic:64", b, n), 2)
    out["ScaleMerge16"] = f2(g("merge", "spread", 16), 2)
    out["ScaleMkl16"] = f2(g("mkl", "spread", 16), 2)
    out["ScaleSpreadOverClose8"] = f2(g("omp:dynamic:64", "spread", 8) / g("omp:dynamic:64", "close", 8), 2)
    out["ScaleSpreadOverClose16"] = f2(g("omp:dynamic:64", "spread", 16) / g("omp:dynamic:64", "close", 16), 2)
    out["ScaleMklSpreadOverClose8"] = f2(g("mkl", "spread", 8) / g("mkl", "close", 8), 2)
    out["ScaleMergeSpreadOverClose8"] = f2(g("merge", "spread", 8) / g("merge", "close", 8), 2)
    md = open(os.path.join(ROOT, "results", "analysis_cpu", "F9_final.md")).read()
    m = re.search(r"spread serial fraction ([\d.]+) %", md)
    out["AmdahlSerialPct"] = f2(float(m.group(1)), 1)
    for exp, k in (("CFSc", "Close"), ("CFSs", "Spread")):
        cyc = tc = 0.0
        for fn in glob.glob(raw(exp, "*.freq")):
            t = open(fn).read()
            a = re.search(r"([\d,]+)\s*,,cycles:u", t)
            b = re.search(r"([\d.,]+),msec,task-clock", t)
            if a and b:
                cyc += float(a.group(1).replace(",", ""))
                tc += float(b.group(1).replace(",", "")) / 1000.0  # CPU-seconds
        out[f"ClockGHz{k}"] = f2(cyc / tc / 1e9, 2)
    out["ScaleVsMkl16"] = f2(gm(pd.concat([_cpu("CFSs").pipe(lambda d: d[d.threads == 16])
                                           .pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med")
                                           .pipe(lambda p: p.mkl / p[["omp:dynamic:64", "merge"]].min(axis=1))])), 2)
    return out


def cpu_profile():
    """D-202 (P1): counters per multiply, MKL vs our kernels; 4 matrices x N in {16, 512}, 16 threads."""
    pm, nnz = _perf_per_multiply(pd.read_csv(raw("P1", "perf.csv")))
    n_ = nnz.reindex(pm.index)
    out = {}
    cyc, ins = pm["cycles:u"], pm["instructions:u"]
    per = lambda col, v, m, N, by="nnzN": pm[col][(m, N, v)] / (n_[(m, N, v)] * (N if by == "nnzN" else 1))  # noqa: E731
    for v, k in (("mkl", "Mkl"), ("omp:dynamic:64", "Row"), ("merge", "Merge")):
        out[f"P1Cyc16{k}"] = f2(per("cycles:u", v, "email-EuAll", 16), 2)
        out[f"P1Br16{k}"] = f2(per("branch-misses:u", v, "email-EuAll", 16, "nnz"), 3)
    ratios = []
    for m in ("email-EuAll", "roadNet-CA", "cora", "web-Google"):
        ratios.append(per("instructions:u", "omp:dynamic:64", m, 512) / per("instructions:u", "mkl", m, 512))
    out["P1InstrRatioMin"], out["P1InstrRatioMax"] = f2(min(ratios), 2), f2(max(ratios), 2)
    cr = [per("cycles:u", "omp:dynamic:64", m, 512) / per("cycles:u", "mkl", m, 512)
          for m in ("roadNet-CA", "web-Google", "cora")]
    out["P1CycRatio512Min"], out["P1CycRatio512Max"] = f2(min(cr), 2), f2(max(cr), 2)
    out["P1L2Row"] = f2(per("r0964:u", "omp:dynamic:64", "roadNet-CA", 512, "nnz"), 0)
    out["P1L2Mkl"] = f2(per("r0964:u", "mkl", "roadNet-CA", 512, "nnz"), 1)
    pw = [(pm["rf045:u"][i] / n_[i]) for i in pm.index]
    out["P1PageWalkMax"] = f"{max(pw):.4f}"
    return out


def cpu_o_sweeps():
    """D-206..D-210: CPU optimization sweeps O1/O3/O4/O5/O6 (results/analysis_cpu/O_pairs.csv, O5_breakeven.csv)."""
    base = os.path.join(ROOT, "results", "analysis_cpu")
    d = pd.read_csv(os.path.join(base, "O_pairs.csv"))
    g = lambda v, m: gm(d[(d.variant == v) & m].speed)  # noqa: E731
    big128 = (d.N >= 128) & d.big
    ge128, ge64 = d.N >= 128, d.N >= 64
    out = {}
    out["CpuO1Gain"] = f2(g("omp:dynamic:64+ntauto", big128), 2)
    out["CpuO1GainMerge"] = f2(g("merge+ntauto", big128), 2)
    out["CpuO1GainAll"] = f2(g("omp:dynamic:64+ntauto", d.N > 0), 2)
    out["CpuO1Small"] = f2(g("omp:dynamic:64+ntauto", ~d.big), 2)
    out["CpuO1CellsBig"] = str(int(((d.variant == "omp:dynamic:64+ntauto") & big128).sum()))
    pf = sorted({v for v in d.variant if "+pf" in v})
    vals = [g(v, ge64) for v in pf]
    out["CpuO3Min"], out["CpuO3Max"] = f2(min(vals), 2), f2(max(vals), 2)
    out["CpuO3Gain"] = f"{out['CpuO3Min']}--{out['CpuO3Max']}"
    kp = sorted({v for v in d.variant if "+kp" in v})
    allk = [g(v, d.N > 0) for v in kp]
    out["CpuO4Min"], out["CpuO4Max"] = f2(min(allk), 2), f2(max(allk), 2)
    out["CpuO4Gain"] = f"{out['CpuO4Min']}--{out['CpuO4Max']}"
    out["CpuO4Auto"] = f2(g("omp:dynamic:64+kpauto", d.N > 0), 2)
    b = [g("omp:dynamic:64+bf16", ge128), g("merge+bf16", ge128)]
    out["CpuO6Omp"], out["CpuO6Merge"] = f2(b[0], 2), f2(b[1], 2)
    out["CpuO6Gain"] = f"{min(b):.2f}--{max(b):.2f}"
    bn = [g("omp:dynamic:64+nt+bf16", ge128), g("merge+nt+bf16", ge128)]
    out["CpuO6NtGain"] = f"{min(bn):.2f}--{max(bn):.2f}"
    # O5: reordering vs original order, best of our kernels; break-even within 800 calls
    r = pd.read_csv(os.path.join(base, "O5_breakeven.csv"))
    for order, k in (("rcm", "Rcm"), ("degree", "Deg"), ("random", "Rand")):
        s_ = r[r.order == order]
        out[f"CpuO5{k}"] = f2(gm(s_.speed), 2)
        out[f"CpuO5{k}Pay"] = str(int((s_.groupby("base").breakeven_calls.min() <= 800).sum()))
        out[f"CpuO5{k}PayPct"] = f"{100 * (s_.groupby('base').breakeven_calls.min() <= 800).mean():.0f}"
    out["CpuO5Graphs"] = str(r.base.nunique())
    out["CpuO5Rcm512"] = f2(gm(r[(r.order == "rcm") & (r.N == 512)].speed), 2)
    return out


CF_EXPS = ("CF1", "CF2", "CF3")


def cpu_final_campaign():
    """CPU final campaign (CF1..CF3, all 118 matrices, 16 threads). The headline (CpuVsVendorBest-*) is our one
    deployable default kernel, `merge` (D-212), against the vendor bar (per-cell min of mkl and aocl, wrong / failed
    cells excluded); CpuOracleVsVendor-* is the per-cell best of our fp32 labels, an upper bound no user can pick in
    advance. bf16: `merge+bf16` against the fp32 vendor bar. Median and range over the replicas present; returns
    nothing until results/raw/CF1.. exist, so the names stay TBD in the PDF until then."""
    have = [e for e in CF_EXPS if glob.glob(raw(e, "cpu_*.csv"))]
    if not have:
        return {}
    per = {}
    for e in have:
        fs = [f for f in glob.glob(raw(e, "cpu_*.csv")) if os.path.exists(f + ".done")]  # finished matrices only
        if not fs:
            continue
        d = pd.concat(pd.read_csv(f, low_memory=False) for f in fs)
        d = d[(d.status == "ok") & (d.threads == 16)]
        v = d.variant.astype(str)
        mine = v.str.startswith(("omp", "blk", "merge")) & ~v.str.contains("bf16|@|\\+pk0|\\+nt0")
        t = d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
        best = t[[c for c in t.columns if c in set(v[mine])]].min(axis=1)  # per-cell oracle over our labels
        ours = t["merge"]                                                   # the deployable default (D-212)
        bf = t["merge+bf16"] if "merge+bf16" in t.columns else pd.Series(np.nan, index=t.index)
        vend = t[[c for c in ("mkl", "aocl") if c in t.columns]].min(axis=1)
        per[e] = pd.DataFrame({"r": vend / ours, "rb": vend / bf, "ro": vend / best,
                               "rm": t["mkl"] / ours}).dropna(how="all")
    have = [e for e in have if e in per]
    if not have:
        return {}
    out = {"CpuReplicas": str(len(have)), "CpuCells": str(int(np.median([per[e].r.notna().sum() for e in have])))}

    def put(name, f, p=2):
        vals = [f(per[e]) for e in have]
        out[f"{name}-median"] = f"{np.median(vals):.{p}f}"
        out[f"{name}-range"] = f"{min(vals):.{p}f}--{max(vals):.{p}f}" if len(have) > 1 else "one replica so far"
    put("CpuVsVendorBest", lambda x: gm(x.r))
    put("CpuVsVendorBf16", lambda x: gm(x.rb))
    put("CpuOracleVsVendor", lambda x: gm(x.ro))
    put("CpuVsMkl", lambda x: gm(x.rm))
    for n in (16, 32, 64, 128, 256, 512):
        sel = lambda x, n=n: x[x.index.get_level_values("N") == n]  # noqa: E731
        out[f"CpuVsVendorBest-N{n}"] = f"{np.median([gm(sel(per[e]).r) for e in have]):.2f}"
        out[f"CpuVsVendorBf16-N{n}"] = f"{np.median([gm(sel(per[e]).rb) for e in have]):.2f}"
    out["CpuWins"] = str(int(np.median([(per[e].r > 1.03).sum() for e in have])))
    out["CpuLosses"] = str(int(np.median([(per[e].r < 1 / 1.03).sum() for e in have])))
    return out


def hybrid_op():
    """D-213: config="hybrid" in the PyTorch op against "auto", 2-layer GCN on the 5060 Ti (X12H, bench_gcn.py,
    7 graphs x 3 hidden widths, fp32 and fp16). Ratios auto / hybrid of the median per-epoch aggregation and epoch time."""
    out = {}
    gm = lambda s: float(np.exp(np.log(s).mean()))  # noqa: E731
    for f, k in (("torch_gcn.csv", "F32"), ("torch_gcn_f16.csv", "F16")):
        path = raw("X12H", f)
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        e = d.pivot_table(index=["graph", "hidden"], columns="backend", values="epoch_ms_med")
        a = d.pivot_table(index=["graph", "hidden"], columns="backend", values="agg_ms_med")
        r = a.ours_auto / a.ours_hybrid
        out[f"HybOpAgg{k}"], out[f"HybOpAggMin{k}"], out[f"HybOpAggMax{k}"] = f2(gm(r), 2), f2(r.min(), 2), f2(r.max(), 2)
        out[f"HybOpEpoch{k}"] = f2(gm(e.ours_auto / e.ours_hybrid), 2)
        out[f"HybOpVsTs{k}"], out[f"AutoOpVsTs{k}"] = f2(gm(a.torch_sparse / a.ours_hybrid), 2), f2(gm(a.torch_sparse / a.ours_auto), 2)
        out["HybOpCells"] = str(len(r))
    return out


def sass_audit():
    """D-214: SASS unroll audit of every kernel in bench_gpu (scripts/profile/sass_audit.sh, job 352429): static LDG
    count on sm_120 over sm_89 per kernel family, and the measured fp16 vs bf16 row-split time (fin_F27 / fin_F27b)."""
    out = {}
    f = raw("SASS_AUDIT", "sass_counts.csv")
    if not os.path.exists(f):
        return out
    d = pd.read_csv(f)
    p = d.pivot_table(index="function", columns="arch", values="ldg")
    p = p[p.sm_89 > 0]
    r = p.sm_120 / p.sm_89
    fn = r.index.to_series()
    crc = fn.str.contains("kernels3crc")
    half, bf = fn.str.contains("6__half"), fn.str.contains("13__nv_bfloat16")
    merge = fn.str.contains("merge_spmm")
    out["SassKernels"], out["SassArchs"] = str(len(d.function.unique())), str(d.arch.nunique())
    out["SassCrcF32Med"] = f2(r[crc & ~half & ~bf].median(), 2)
    out["SassCrcBfMed"] = f2(r[crc & bf].median(), 2)
    out["SassCrcF16Min"], out["SassCrcF16Max"] = f2(r[crc & half].min(), 2), f2(r[crc & half].max(), 2)
    out["SassMergeMin"], out["SassMergeMed"] = f2(r[merge].min(), 2), f2(r[merge].median(), 2)
    leg = fn.str.contains("legacy")
    out["SassLegacyMin"], out["SassLegacyMax"] = f2(r[leg].min(), 2), f2(r[leg].max(), 2)
    # measured: fp16 and bf16 row split, same configs, matrices and N on the 5060 Ti
    fs = glob.glob(raw("fin_F27", "gpu_*.csv")) + glob.glob(raw("fin_F27b", "gpu_*.csv"))
    t = pd.concat([pd.read_csv(x, low_memory=False, usecols=["variant", "matrix", "N", "time_ms_med", "status"]) for x in fs])
    t = t[(t.status == "ok") & t.variant.str.startswith("crc_")]
    t["prec"] = np.where(t.variant.str.endswith("_bf16"), "bf16", np.where(t.variant.str.endswith("_f16"), "f16", ""))
    t["base"] = t.variant.str.replace(r"_(bf16|f16)$", "", regex=True)
    q = t[t.prec != ""].pivot_table(index=["matrix", "N", "base"], columns="prec", values="time_ms_med", aggfunc="median").dropna()
    gm = lambda s: float(np.exp(np.log(s).mean()))  # noqa: E731
    b = q.groupby(level=["matrix", "N"]).min()
    out["SassF16Cells"] = f"{len(q):,}"
    out["SassBfOverF16Best"] = f2(gm(b.bf16 / b.f16), 2)
    per = q.assign(cfg=q.index.get_level_values("base").str.extract(r"(cf\d+)_rpb\d+_(v\d)").agg("_".join, axis=1).values)
    g = per.groupby("cfg").apply(lambda x: gm(x.bf16 / x.f16))
    out["SassBfOverF16Min"], out["SassBfOverF16Max"] = f2(g.min(), 2), f2(g.max(), 2)
    return out


def compiler_stage():
    """D-217: G8b (job 355240, scripts/slurm/g8b.sbatch): the authors' CF 1 / CF 2 kernels under every sm_120 toolkit
    (CUDA 12.8 .. 13.3), PTX ld.global for compute_89 vs compute_120, and compute_89 PTX assembled for sm_120."""
    out = {}
    base = raw("G8b")
    if not os.path.exists(os.path.join(base, "DONE")):
        return out
    gm = lambda s: float(np.exp(np.log(np.asarray(s, float)).mean()))  # noqa: E731

    def abl(tag):
        d = pd.read_csv(os.path.join(base, tag, "ablation.csv"))
        return d.set_index(["matrix", "N", "variant"]).ms_median

    def ldg(tag, kern):  # SASS LDG count of one kernel, e.g. "legacy::spmm_test1<float>"
        for line in open(os.path.join(base, tag, "sass_counts.txt")):
            if kern in line:
                return int(re.search(r"LDG=(\d+)", line).group(1))

    def ratio(a, va, b, vb):  # geomean over cells of a[va] / b[vb]
        x, y = a.xs(va, level="variant"), b.xs(vb, level="variant")
        return gm((x / y.reindex(x.index)).dropna())

    tags = ["cu128", "cu129", "cu130", "cu131", "cu132", "cu133"]
    t = {k: abl(k) for k in tags + ["ptx89_sm120"]}
    l1 = [ratio(t[k], "L1", t[k], "O1") for k in tags]
    l2 = [ratio(t[k], "L2", t[k], "O2") for k in tags]
    out["GEightbToolkits"] = "12.8--13.3"
    out["GEightbLdgCFOne"] = str(ldg("cu129", "legacy::spmm_test1<float>"))
    out["GEightbLdgCFTwo"] = str(ldg("cu129", "legacy::spmm_test2<float>"))
    same = all(ldg(k, "legacy::spmm_test1<float>") == ldg("cu129", "legacy::spmm_test1<float>") and
               ldg(k, "legacy::spmm_test2<float>") == ldg("cu129", "legacy::spmm_test2<float>") for k in tags)
    if not same:
        raise ValueError("authors' LDG counts differ across toolkits: update the text")
    out["GEightbLOneMin"], out["GEightbLOneMax"] = f2(min(l1), 2), f2(max(l1), 2)
    out["GEightbLTwoMin"], out["GEightbLTwoMax"] = f2(min(l2), 2), f2(max(l2), 2)
    ptx = {}
    for line in open(os.path.join(base, "ptx_counts.txt")):
        m = re.match(r"(\d+) void legacy::spmm_test(\d)<float>.*ld\.global=(\d+)", line)
        if m:
            ptx[(m.group(1), m.group(2))] = m.group(3)
    out["GEightbPtxEightyNineCFOne"], out["GEightbPtxOneTwentyCFOne"] = ptx[("89", "1")], ptx[("120", "1")]
    out["GEightbPtxEightyNineCFTwo"], out["GEightbPtxOneTwentyCFTwo"] = ptx[("89", "2")], ptx[("120", "2")]
    out["GEightbViaPtxLdgCFOne"] = str(ldg("ptx89_sm120", "legacy::spmm_test1<float>"))
    out["GEightbViaPtxLdgCFTwo"] = str(ldg("ptx89_sm120", "legacy::spmm_test2<float>"))
    p, n = t["ptx89_sm120"], t["cu129"]
    out["GEightbViaPtxSelfCFOne"] = f2(ratio(p, "L1", n, "L1"), 2)  # time over the native sm_120 build
    out["GEightbViaPtxSelfCFTwo"] = f2(ratio(p, "L2", n, "L2"), 2)
    out["GEightbViaPtxOursCFOne"] = f2(ratio(p, "L1", n, "O1"), 2)  # time over our native paper config
    out["GEightbViaPtxOursCFTwo"] = f2(ratio(p, "L2", n, "O2"), 2)
    oo = [ratio(p, v, n, v) for v in ("O1", "O2")]
    out["GEightbViaPtxOwn"] = f2(gm(oo), 2)
    d = pd.read_csv(os.path.join(base, "ptx89_sm120", "ablation.csv"))
    out["GEightbViaPtxMaxDiff"] = f2(d.max_abs_diff_vs_O.max(), 0)
    old = [open(os.path.join(base, "cu122_old", f)).read().replace("\r", "")
           for f in ("sass_counts.txt", "sass_counts_cu129.txt")]
    keep = lambda s: [x for x in s.splitlines() if "legacy::" in x]  # noqa: E731
    out["GEightbOldSame"] = "identical" if keep(old[0]) == keep(old[1]) else "different"
    return out


def cpu_merge_vs_labels():
    """D-212 addendum: merge against our other single fp32 CPU labels, per N, on the full CPU final campaign (CF1..CF3,
    16 threads): the largest shortfall of merge behind the best other label at any N (replica median, percent)."""
    gaps, wins = [], []
    for e in CF_EXPS:
        fs = [f for f in glob.glob(raw(e, "cpu_*.csv")) if os.path.exists(f + ".done")]
        if not fs:
            continue
        d = pd.concat(pd.read_csv(f, low_memory=False) for f in fs)
        d = d[(d.status == "ok") & (d.threads == 16)]
        t = d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
        labs = [c for c in t.columns if c.startswith(("omp", "merge", "blk")) and not any(x in c for x in ("bf16", "@", "+pk0", "+nt0"))]
        by = {c: (t["merge"] / t[c]).groupby(level="N").apply(gm) for c in labs if c != "merge"}  # > 1: c faster than merge
        b = pd.DataFrame(by).max(axis=1)
        gaps.append(b.max())
        wins.append(int((b <= 1.01).sum()))
    if not gaps:
        return {}
    return {"CpuMergeGapPct": f"{100 * (float(np.median(gaps)) - 1):.0f}", "CpuMergeBestN": str(int(np.median(wins)))}


def cpu_ablation_final():
    """CFA (CPU final campaign ablation, final code): leave-one-out of the two defaults on `merge`, profile set
    (18 matrices), 16 threads, same process: short-row packing (+pk0) at N <= 32, non-temporal stores (+nt0) at N >= 128,
    and the opt-in bf16 B (+bf16) at N >= 128. Ratios > 1: the default (or bf16) is faster."""
    fs = glob.glob(raw("CFA", "cpu_*.csv"))
    if not fs:
        return {}
    d = pd.concat(pd.read_csv(f, low_memory=False) for f in fs)
    d = d[(d.status == "ok") & (d.threads == 16)]
    t = d.pivot_table(index=["matrix", "N"], columns="variant", values="time_ms_med", aggfunc="min")
    n = t.index.get_level_values("N")
    return {"CfaMatrices": str(t.index.get_level_values("matrix").nunique()),
            "CfaPk": f2(gm((t["merge+pk0"] / t["merge"])[n <= 32])),
            "CfaNt": f2(gm((t["merge+nt0"] / t["merge"])[n >= 128])),
            "CfaBf16": f2(gm((t["merge"] / t["merge+bf16"])[n >= 128]))}


def skew_mechanism():
    """D-219: H3M, why the skew penalty is mostly a GPU effect. Grid at CoV 16 vs CoV 0, N = 16, geomean over d (keep),
    median over d (idle shares)."""
    out = {}
    if not os.path.exists(os.path.join(AF, "H3M", "cells.csv")):
        return out
    c = pd.read_csv(os.path.join(AF, "H3M", "cells.csv"))
    c = c[(c.N == 16) & (c.c == 16)]
    k = lambda s: gm(c[c.series == s].keep)  # noqa: E731
    out["HmCpuSixteen"], out["HmCpuOne"] = f2(k("omp:dynamic:64@16t")), f2(k("omp:dynamic:64@1t"))
    out["HmCpuIdle"] = str(round(100 * float(c[c.series == "omp:dynamic:64@16t"].idle.median())))
    out["HmRow"], out["HmMerge"] = f2(k("crc_cf1_rpb4_v1_ldg1_sw0")), f2(k("crc_cf2_rpb4_v1_ldg1_sw0_mp128"))
    n = pd.read_csv(os.path.join(AF, "H3M", "ncu.csv"))
    n = n[(n.N == 16) & (n.c == 16)]
    out["HmSmIdle"] = str(round(100 * float(n[n.variant == "crc_cf1_rpb4_v1_ldg1_sw0"].sm_idle.median())))
    out["HmLanesMin"] = f"{float(n[n.variant == 'crc_cf1_rpb4_v1_ldg1_sw0'].lanes.median()):.1f}"
    return out


def explainer_tests():
    """D-221: tests B-D (other CPUs, CPU bf16 training, GPU FP32 peak). Test E was dropped (no csrmm2 in CUDA 11)."""
    out = {}
    xb = os.path.join(AF, "XB")
    if os.path.exists(os.path.join(xb, "per_N.csv")):
        sk, si = pd.read_csv(os.path.join(xb, "cells_skylake.csv")), pd.read_csv(os.path.join(xb, "cells_siena.csv"))
        pn = pd.read_csv(os.path.join(xb, "per_N.csv"))
        out["XbSkxVsMkl"] = f2(gm(sk.vs_mkl))
        out["XbSkxNSixteen"] = f2(float(pn[(pn.cpu == "skylake") & (pn.N == 16)].vs_mkl.iloc[0]))
        out["XbSkxNFiveTwelve"] = f2(float(pn[(pn.cpu == "skylake") & (pn.N == 512)].vs_mkl.iloc[0]))
        out["XbSienaVsBest"], out["XbSienaVsMkl"], out["XbSienaVsAocl"] = f2(gm(si.vs_best)), f2(gm(si.vs_mkl)), f2(gm(si.vs_aocl))
    xc = os.path.join(AF, "XC", "drift.csv")
    if os.path.exists(xc):
        d = pd.read_csv(xc)
        ok = lambda m: int(d[d["mode"] == m]["accept"].astype(str).eq("True").sum())  # noqa: E731
        out["XcRows"] = str(int((d["mode"] == "cpu_bf16").sum()))
        out["XcBfPass"], out["XcCtrlPass"], out["XcGpuStylePass"] = str(ok("cpu_bf16")), str(ok("f32_coo")), str(ok("gpu_style_bf16"))
        out["XcBfFail"], out["XcCtrlFail"] = str(int(out["XcRows"]) - ok("cpu_bf16")), str(int(out["XcRows"]) - ok("f32_coo"))
        out["XcGpuStyleFail"] = str(int(out["XcRows"]) - ok("gpu_style_bf16"))
    fs = glob.glob(raw("XD", "fma_*.csv"))
    if fs:
        x = pd.read_csv(fs[0]).iloc[0]
        out["XdTflops"], out["XdTheory"] = f"{x.tflops_measured:.1f}", f"{x.tflops_theoretical:.1f}"
        out["XdPct"] = f"{100 * x.tflops_measured / x.tflops_theoretical:.0f}"
        out["XdClockGHz"] = f"{x.clock_mhz_measured / 1000:.2f}"
        bw = gpu_bandwidth().get("GpuReadFivek")
        if bw:
            out["XdRidge"] = f"{1000 * x.tflops_measured / float(bw):.0f}"
    return out


SOURCES = [stream, replicas_x12, campaign_nov2026, gpu_bandwidth, z1, gpu_headline, gpu_cross_generation, gpu_2080_retrain, gpu_pro6000_retrain,
           gpu_authors_codegen, gpu_repro_first_campaign, gpu_t1, gpu_balance, gpu_negative_and_micro, gpu_bf16_headline, gpu_external,
           gpu_end_to_end, selector_eval, hybrid_op, sass_audit, compiler_stage, cpu_stream_nodes, cpu_mkl_path, cpu_aocl, cpu_scaling, cpu_profile, cpu_o_sweeps, cpu_final_campaign, cpu_merge_vs_labels, cpu_ablation_final, skew_mechanism, explainer_tests]


def esc(v: str) -> str:
    return v.replace("%", r"\%")


def main():
    vals, failed = {}, []
    for fn in SOURCES:
        try:
            vals.update(fn())
        except Exception as e:  # a missing result leaves its names undefined: they print as TBD in the PDF
            failed.append(f"{fn.__name__}: {e}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("% GENERATED by scripts/analysis/make_numbers.py -- do not edit by hand.\n")
        for k in sorted(vals):
            f.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{esc(vals[k])}}}\n")
    print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(vals)} values")
    for m in failed:
        print("  skipped", m, file=sys.stderr)


if __name__ == "__main__":
    main()
