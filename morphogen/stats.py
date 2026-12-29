"""Statistics over seeds: sample SD, bootstrap CI, Holm correction."""
from __future__ import annotations

import numpy as np


def sd(v) -> float:
    """Sample standard deviation (ddof = 1); 0 for a single value."""
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def mean_sd(v, digits: int = 2) -> str:
    return f"{np.mean(v):.{digits}f} ± {sd(v):.{digits}f}"


def bootstrap_ci(v, n: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. Too narrow for very small samples such as 5 seeds."""
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def holm(p: dict) -> dict:
    """Holm-adjusted p-values, same keys."""
    out, worst = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1.0, (len(p) - i) * p[k]))
        out[k] = worst
    return out
