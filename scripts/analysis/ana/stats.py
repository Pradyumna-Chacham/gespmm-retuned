"""Statistics used across the analysis: geometric means with bootstrap CIs, paired tests,
rank correlation, Amdahl fits. Deterministic (fixed seeds) so reruns give identical reports."""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats

SEED = 20261017


def geomean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if x.size else float("nan")


def geomean_ci(x, n_boot: int = 10000, level: float = 0.95) -> tuple[float, float, float]:
    """Geomean and a percentile bootstrap CI over the items (matrices)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return (float("nan"),) * 3
    if x.size == 1:
        return float(x[0]), float("nan"), float("nan")
    rng = np.random.default_rng(SEED)
    logs = np.log(x)
    boots = logs[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(np.exp(logs.mean())), float(np.exp(lo)), float(np.exp(hi))


def wilcoxon_p(a, b) -> float:
    """Paired two-sided Wilcoxon signed-rank p on log times (NaN when too few pairs)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if ok.sum() < 6:
        return float("nan")
    d = np.log(a[ok]) - np.log(b[ok])
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def spearman(x, y) -> tuple[float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return float("nan"), float("nan"), int(ok.sum())
    r = stats.spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), int(ok.sum())


def amdahl_fit(threads, speedup) -> float:
    """Serial fraction s minimising squared error of S(p) = 1 / (s + (1 - s) / p)."""
    p, s_obs = np.asarray(threads, float), np.asarray(speedup, float)
    ok = np.isfinite(p) & np.isfinite(s_obs)
    if ok.sum() < 3:
        return float("nan")
    p, s_obs = p[ok], s_obs[ok]
    res = optimize.minimize_scalar(lambda s: np.sum((1 / (s + (1 - s) / p) - s_obs) ** 2), bounds=(0, 1),
                                   method="bounded")
    return float(res.x)


# Between-run noise (D-184, X12 replicas on 3 nodes): median CV 0.71 %, so a ratio of two timings from
# different runs has CV ~ sqrt(2) x 0.71 % ~ 1.0 %; two of those is the cross-run tie floor.
CROSS_RUN_TIE_FLOOR = 0.02


def tie_threshold(cv_a: float, cv_b: float, cross_run: bool = False) -> float:
    """Relative difference below which two timings count as a tie: 2 x the larger trial CV, at least 1%
    when both come from the same run (same process, same node), at least 2% when they come from different
    runs (D-184: node offsets of about +-0.7 % that the trial CV does not see)."""
    floor = CROSS_RUN_TIE_FLOOR if cross_run else 0.01
    cvs = [c for c in (cv_a, cv_b) if np.isfinite(c)]
    return max(floor, 2 * max(cvs)) if cvs else floor
