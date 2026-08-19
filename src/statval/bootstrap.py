"""Nonparametric bootstrap for a scalar statistic.

The bootstrap approximates the sampling distribution of a statistic by
resampling the observed sample with replacement. It does not repair
dependence, selection, or a broken sampling model; those have to be
handled in the design of the resampling scheme. The implementation here
is iid resampling with a caller-supplied generator so that the same seed
reproduces the same replicates.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from statval._rng import get_rng

Statistic = Callable[[NDArray[np.float64]], float]


def bootstrap_replicates(
    sample: ArrayLike,
    statistic: Statistic,
    n_boot: int = 1000,
    seed: int | np.random.Generator | None = 2026,
) -> NDArray[np.float64]:
    """Iid bootstrap replicates of a scalar statistic."""
    x = np.asarray(sample, dtype=float).reshape(-1)
    if x.size < 2:
        raise ValueError("need at least two observations")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    rng = get_rng(seed)
    n = x.size
    replicates = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        replicates[b] = float(statistic(x[idx]))
    return replicates


def bootstrap_percentile_interval(
    sample: ArrayLike,
    statistic: Statistic,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[float, float, NDArray[np.float64]]:
    """Percentile bootstrap interval and the underlying replicates."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    replicates = bootstrap_replicates(sample, statistic, n_boot=n_boot, seed=seed)
    lower = float(np.quantile(replicates, alpha / 2.0))
    upper = float(np.quantile(replicates, 1.0 - alpha / 2.0))
    return lower, upper, replicates


def pairs_bootstrap_slope(
    x: ArrayLike,
    y: ArrayLike,
    n_boot: int = 800,
    seed: int | np.random.Generator | None = 2026,
) -> NDArray[np.float64]:
    """Pairs bootstrap of the OLS slope in a simple linear regression.

    Each replicate redraws observation pairs (x_i, y_i) with replacement
    and recomputes the slope. The same seed yields the same slope vector.
    """
    xa = np.asarray(x, dtype=float).reshape(-1)
    ya = np.asarray(y, dtype=float).reshape(-1)
    if xa.size != ya.size:
        raise ValueError("x and y must have the same length")
    if xa.size < 3:
        raise ValueError("need at least three pairs")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    rng = get_rng(seed)
    n = xa.size
    slopes = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = xa[idx]
        yb = ya[idx]
        var_x = float(np.var(xb, ddof=1))
        if var_x <= 0.0:
            slopes[b] = np.nan
            continue
        cov = float(np.cov(xb, yb, ddof=1)[0, 1])
        slopes[b] = cov / var_x
    return slopes


def mean_statistic(sample: NDArray[np.float64]) -> float:
    return float(np.mean(sample))


def median_statistic(sample: NDArray[np.float64]) -> float:
    return float(np.median(sample))
