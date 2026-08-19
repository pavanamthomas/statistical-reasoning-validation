"""Confidence intervals and Monte Carlo coverage checks.

A 95% interval procedure has 95% coverage if, in repeated sampling from
the same DGP, 95% of realised intervals contain the target parameter.
A single realised interval either covers or it does not; the 95% does
not attach to that one interval as a posterior probability without extra
assumptions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from statval._rng import get_rng


def mean_t_interval(x: ArrayLike, alpha: float = 0.05) -> tuple[float, float]:
    """Equal-tailed Student-t interval for a mean, iid sampling.

    Uses the usual sample mean and sample standard deviation with
    ``n - 1`` degrees of freedom.
    """
    arr = np.asarray(x, dtype=float).reshape(-1)
    n = arr.size
    if n < 2:
        raise ValueError("need at least two observations")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean - tcrit * se, mean + tcrit * se


def interval_covers(interval: tuple[float, float], truth: float) -> bool:
    low, high = interval
    return bool(low <= truth <= high)


def simulate_mean_coverage(
    n: int,
    n_reps: int = 1200,
    alpha: float = 0.05,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, float]:
    """Monte Carlo coverage of the Student-t mean interval.

    Draws are iid Normal(loc, scale^2), which matches the textbook
    sampling model of the interval. The reported coverage is a simulation
    estimate; its Monte Carlo standard error is
    ``sqrt(p_hat (1 - p_hat) / n_reps)``.
    """
    if n < 2 or n_reps <= 0:
        raise ValueError("n must be at least 2 and n_reps must be positive")
    rng = get_rng(seed)
    draws = rng.normal(loc=loc, scale=scale, size=(n_reps, n))
    means = draws.mean(axis=1)
    ses = draws.std(axis=1, ddof=1) / np.sqrt(n)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    low = means - tcrit * ses
    high = means + tcrit * ses
    covers = (low <= loc) & (loc <= high)
    rate = float(covers.mean())
    mc_se = float(np.sqrt(rate * (1.0 - rate) / n_reps))
    return {
        "coverage": rate,
        "nominal": 1.0 - alpha,
        "mc_se": mc_se,
        "mean_width": float((high - low).mean()),
        "n": float(n),
        "n_reps": float(n_reps),
    }


def coverage_replicates(
    n: int,
    n_reps: int,
    alpha: float = 0.05,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> NDArray[np.bool_]:
    """Boolean coverage indicators, one per Monte Carlo replicate."""
    rng = get_rng(seed)
    draws = rng.normal(loc=loc, scale=scale, size=(n_reps, n))
    means = draws.mean(axis=1)
    ses = draws.std(axis=1, ddof=1) / np.sqrt(n)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    low = means - tcrit * ses
    high = means + tcrit * ses
    return (low <= loc) & (loc <= high)
