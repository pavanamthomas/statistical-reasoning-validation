"""Sampling distributions: LLN, CLT, and Monte Carlo sampling variability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from statval._rng import get_rng


def sample_means(
    n: int,
    n_reps: int,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> NDArray[np.float64]:
    """Draw ``n_reps`` independent sample means of size ``n`` from N(loc, scale^2).

    This is a simulation of the sampling distribution of the mean.
    """
    if n <= 0 or n_reps <= 0:
        raise ValueError("n and n_reps must be positive")
    rng = get_rng(seed)
    draws = rng.normal(loc=loc, scale=scale, size=(n_reps, n))
    return draws.mean(axis=1)


def mse_of_mean(
    n: int,
    n_reps: int,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> float:
    """Monte Carlo MSE of the sample mean around the true mean ``loc``.

    For iid draws with variance ``scale**2``, the exact MSE is ``scale**2 / n``.
    The simulation estimate should track that rate as ``n`` grows.
    """
    means = sample_means(n=n, n_reps=n_reps, loc=loc, scale=scale, seed=seed)
    return float(np.mean((means - loc) ** 2))


def lln_mse_path(
    n_grid: list[int] | tuple[int, ...] | NDArray[np.integer],
    n_reps: int = 400,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, NDArray[np.float64]]:
    """MSE of the sample mean at several sample sizes.

    Under the law of large numbers the sample mean converges in probability
    to ``loc``; for finite variance the MSE declines as ``scale**2 / n``.
    """
    rng = get_rng(seed)
    ns = np.asarray(list(n_grid), dtype=int)
    mses = np.empty(ns.size, dtype=float)
    exact = np.empty(ns.size, dtype=float)
    for i, n in enumerate(ns):
        mses[i] = mse_of_mean(n=int(n), n_reps=n_reps, loc=loc, scale=scale, seed=rng)
        exact[i] = (scale * scale) / float(n)
    return {"n": ns.astype(float), "mse": mses, "exact_mse": exact}


def clt_standardized_means(
    n: int,
    n_reps: int,
    distribution: str = "exponential",
    seed: int | np.random.Generator | None = 2026,
) -> NDArray[np.float64]:
    """Standardized sample means for a non-Gaussian parent distribution.

    The exponential parent is skewed. The CLT says that
    ``sqrt(n) (bar X_n - mu) / sigma`` converges in distribution to N(0, 1).
    This function returns the finite-n standardised means; it does not claim
    that n is large enough for a good normal approximation.
    """
    if n <= 1 or n_reps <= 0:
        raise ValueError("n must exceed 1 and n_reps must be positive")
    rng = get_rng(seed)
    if distribution == "exponential":
        draws = rng.exponential(scale=1.0, size=(n_reps, n))
        mu = 1.0
        sigma = 1.0
    elif distribution == "uniform":
        draws = rng.uniform(0.0, 1.0, size=(n_reps, n))
        mu = 0.5
        sigma = float(np.sqrt(1.0 / 12.0))
    else:
        raise ValueError("distribution must be 'exponential' or 'uniform'")
    means = draws.mean(axis=1)
    return (means - mu) / (sigma / np.sqrt(n))


@dataclass(frozen=True)
class SamplingVariability:
    n: int
    n_reps: int
    mean_of_means: float
    sd_of_means: float
    exact_se: float


def sampling_variability(
    n: int,
    n_reps: int = 500,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> SamplingVariability:
    """Summarise Monte Carlo sampling variability of the mean.

    The exact standard error of the mean is ``scale / sqrt(n)`` under iid
    sampling with variance ``scale**2``.
    """
    means = sample_means(n=n, n_reps=n_reps, loc=loc, scale=scale, seed=seed)
    return SamplingVariability(
        n=n,
        n_reps=n_reps,
        mean_of_means=float(means.mean()),
        sd_of_means=float(means.std(ddof=1)),
        exact_se=float(scale / np.sqrt(n)),
    )
