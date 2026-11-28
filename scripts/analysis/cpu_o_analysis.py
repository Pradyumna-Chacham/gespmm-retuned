"""CPU phase O sweeps (CPU.md section 2, CPU_O_SPEC.md): each optimisation against its base variant in the same process.

  .venv/bin/python scripts/analysis/cpu_o_analysis.py   -> results/analysis_cpu/O_SUMMARY.md, O_pairs.csv, O5_breakeven.csv

Speed = base time ÷ variant time (> 1: the optimisation is faster), geomean over (matrix, N) cells, per set (p = 18-matrix
profile set, s = 12-matrix scaling set; both pooled unless split). "C > L3" = M·N·4 bytes above one CCD's 32 MiB L3.
Win / loss = faster / slower by more than 3 % (the same-run tie floor is 1 %; 3 % is CPU.md's acceptance step).
O5 compares the default group's best time on <base>@<order> with the original order, and the break-even number of calls
= relabel time ÷ per-call saving, with the relabel time of all three orders charged to each one (an upper bound).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(REPO, "results", "raw")
OUT = os.path.join(REPO, "results", "analysis_cpu")
L3 = 32 * 2**20


def gmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def read(*exps: str) -> pd.DataFrame:
    fs = [f for e in exps for f in glob.glob(os.path.join(RAW, e, "cpu_*.csv")) if os.path.getsize(f) > 0]
    d = pd.concat([pd.read_csv(f, low_memory=False).assign(set=e[-1]) for e in exps
                   for f in glob.glob(os.path.join(RAW, e, "cpu_*.csv")) if os.path.getsize(f) > 0], ignore_index=True)
    return d


def pairs(d: pd.DataFrame, item: str) -> pd.DataFrame:
    ok = d[(d.status == "ok") & (d.correct == 1)]
    t = ok.pivot_table(index=["set", "matrix", "N", "M"], columns="variant", values="time_ms_med", aggfunc="min")
    pre = ok.pivot_table(index=["set", "matrix", "N", "M"], columns="variant", values="preprocess_ms", aggfunc="min")
    rows = []
    for v in t.columns:
        if "+" not in v or v.startswith("mkl"):
            continue
        base = v.split("+")[0]
        if base not in t.columns:
            continue
        s = (t[base] / t[v]).rename("speed")
        r = s.reset_index()
        r["variant"], r["base"], r["item"] = v, base, item
        r["pre_calls"] = (pre[v] / t[v]).reindex(s.index).to_numpy() if v in pre else np.nan
        rows.append(r)
    p = pd.concat(rows, ignore_index=True)
    p["big"] = p.M * p.N * 4 > L3
    return p


def table(p: pd.DataFrame) -> list[str]:
    L = ["| variant | cells | all | N ≥ 128 | N ≥ 128, C > L3 | C ≤ L3 | wins / losses (3 %) | by N (16 … 512) | preprocess (calls) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v, s in p.groupby("variant"):
        hi = s[s.N >= 128]
        byn = " / ".join(f"{gmean(g.speed):.3f}" for _, g in s.groupby("N"))
        pc = s.pre_calls.dropna()
        L.append(f"| `{v}` | {len(s)} | {gmean(s.speed):.3f} | {gmean(hi.speed):.3f} | {gmean(hi[hi.big].speed):.3f} "
                 f"({int(hi.big.sum())}) | {gmean(s[~s.big].speed):.3f} | {int((s.speed > 1.03).sum())} / "
                 f"{int((s.speed < 1 / 1.03).sum())} | {byn} | {pc.median():.2f} |" if len(pc) else
                 f"| `{v}` | {len(s)} | {gmean(s.speed):.3f} | {gmean(hi.speed):.3f} | {gmean(hi[hi.big].speed):.3f} "
                 f"({int(hi.big.sum())}) | {gmean(s[~s.big].speed):.3f} | {int((s.speed > 1.03).sum())} / "
                 f"{int((s.speed < 1 / 1.03).sum())} | {byn} | – |")
    return L


def o5() -> tuple[pd.DataFrame, list[str]]:
    d = read("O5")
    ok = d[(d.status == "ok") & (d.correct == 1) & (d.threads == 16)]
    ours = ok[~ok.variant.isin(["mkl", "serial"])]
    best = ours.groupby(["matrix", "N"]).time_ms_med.min().reset_index()
    best["base"] = best.matrix.str.split("@").str[0]
    best["order"] = best.matrix.map(lambda m: m.split("@")[1] if "@" in m else "original")
    orig = best[best.order == "original"].set_index(["base", "N"]).time_ms_med
    rl = pd.read_csv(os.path.join(RAW, "O5", "relabel_time.csv")).set_index("matrix").relabel_s_all3orders
    r = best[best.order != "original"].copy()
    r["t_orig"] = [orig.get((b, n), np.nan) for b, n in zip(r.base, r.N)]
    r["speed"] = r.t_orig / r.time_ms_med
    r["relabel_ms"] = r.base.map(rl) * 1e3
    save = r.t_orig - r.time_ms_med
    r["breakeven_calls"] = np.where(save > 0, r.relabel_ms / save, np.inf)
    L = ["| order | cells | speed vs original (geomean) | N = 512 | faster > 3 % | break-even ≤ 800 calls: matrices (share) |",
         "|---|---|---|---|---|---|"]
    nb = r.base.nunique()
    for o, s in r.groupby("order"):
        mat_ok = s.groupby("base").breakeven_calls.min() <= 800
        L.append(f"| {o} | {len(s)} | {gmean(s.speed):.3f} | {gmean(s[s.N == 512].speed):.3f} | "
                 f"{int((s.speed > 1.03).sum())} | {int(mat_ok.sum())} of {nb} ({mat_ok.mean():.0%}) |")
    L.append(f"\nRelabel time (all three orders, one `tools/relabel` run incl. I/O): median {rl.median():.3f} s, "
             f"max {rl.max():.3f} s over {len(rl)} matrices.")
    return r, L


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    allp, L = [], ["# CPU phase O sweeps (spread binding, 16 threads, same-process pairs)", ""]
    for item, exps, rule in (("O1", ("O1p", "O1s"), "≥ 3 % at N ≥ 128 on C > L3, no loss on small (size-gated)"),
                             ("O3", ("O3p", "O3s"), "≥ 3 % geomean at N ≥ 64"),
                             ("O4", ("O4p", "O4s"), "≥ 1.15× on C > L3 at N ≥ 128, no regression on matrices that fit"),
                             ("O6", ("O6p", "O6s"), "≥ 1.3× at N ≥ 128 (accuracy gate: bf16-rounded reference)")):
        d = read(*exps)
        bad = d[(d.status != "ok") | (d.correct != 1)]
        p = pairs(d, item)
        allp.append(p)
        L += [f"## {item} (accept: {rule})", "",
              f"{len(d)} rows, {len(bad)} not ok / not correct"
              + (f" ({', '.join(f'{v}: {n}' for v, n in bad.groupby(['variant', 'status']).size().items())})" if len(bad) else ""),
              ""] + table(p)
        if item == "O3":
            hi = p[p.N >= 64]
            L.append("\nO3 at N ≥ 64: " + ", ".join(f"`{v}` {gmean(s.speed):.3f}" for v, s in hi.groupby("variant")))
        if item == "O6":
            ok = d[(d.status == "ok") & d.variant.str.contains("bf16")]
            L.append(f"\nO6 max_err (vs the bf16-rounded reference): median {ok.max_err.median():.2e}, max {ok.max_err.max():.2e}")
        L.append("")
    r, L5 = o5()
    L += ["## O5 reordering (accept: break-even ≤ 800 calls on ≥ 30 % of matrices)", ""] + L5
    pd.concat(allp).to_csv(os.path.join(OUT, "O_pairs.csv"), index=False)
    r.to_csv(os.path.join(OUT, "O5_breakeven.csv"), index=False)
    open(os.path.join(OUT, "O_SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
