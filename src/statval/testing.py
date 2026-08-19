"""Hypothesis testing, error rates, power, and a small misuse demonstration.

A p-value is a tail probability computed under a specified null sampling
model. It is not P(H0 is true | data), and a large p-value is not evidence
that the effect is zero. The functions below compute tests, estimate Type I
and Type II behaviour by simulation, and record one numerical illustration
of how sample size and effect size can be misread from a significance star.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from statval._rng import get_rng


def one_sample_t_pvalue(x: ArrayLike, mu0: float = 0.0) -> float:
    """Two-sided one-sample t-test p-value for H0: E[X] = mu0."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError("need at least two observations")
    result = stats.ttest_1samp(arr, popmean=mu0)
    return float(result.pvalue)


def cohens_d_one_sample(x: ArrayLike, mu0: float = 0.0) -> float:
    """One-sample Cohen's d: (mean - mu0) / sample sd."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    sd = float(arr.std(ddof=1))
    if sd <= 0.0:
        raise ValueError("sample standard deviation must be positive")
    return float((arr.mean() - mu0) / sd)


def simulate_type_i_rate(
    n: int,
    n_reps: int = 800,
    alpha: float = 0.05,
    mu0: float = 0.0,
    seed: int | np.random.Generator | None = 2026,
) -> float:
    """Rejection rate of a two-sided t-test when the null is true.

    Draws are N(mu0, 1). The Monte Carlo rate estimates the Type I error
    of the nominal level-``alpha`` test.
    """
    if n < 2 or n_reps <= 0:
        raise ValueError("n must be at least 2 and n_reps must be positive")
    rng = get_rng(seed)
    draws = rng.normal(loc=mu0, scale=1.0, size=(n_reps, n))
    pvalues = np.asarray(stats.ttest_1samp(draws, popmean=mu0, axis=1).pvalue, dtype=float)
    return float(np.mean(pvalues < alpha))


def simulate_power(
    n: int,
    delta: float,
    n_reps: int = 600,
    alpha: float = 0.05,
    sigma: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> float:
    """Monte Carlo power of a two-sided t-test of H0: mu = 0.

    The true mean is ``delta``. Power is the probability of rejecting H0
    at level ``alpha``. Type II error is one minus power.
    """
    if n < 2 or n_reps <= 0:
        raise ValueError("n must be at least 2 and n_reps must be positive")
    rng = get_rng(seed)
    draws = rng.normal(loc=delta, scale=sigma, size=(n_reps, n))
    pvalues = np.asarray(stats.ttest_1samp(draws, popmean=0.0, axis=1).pvalue, dtype=float)
    return float(np.mean(pvalues < alpha))


def power_curve(
    n_grid: list[int] | tuple[int, ...],
    delta: float,
    n_reps: int = 400,
    alpha: float = 0.05,
    sigma: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, NDArray[np.float64]]:
    """Estimated power as a function of sample size at a fixed effect size."""
    rng = get_rng(seed)
    ns = np.asarray(list(n_grid), dtype=int)
    powers = np.empty(ns.size, dtype=float)
    for i, n in enumerate(ns):
        powers[i] = simulate_power(
            n=int(n),
            delta=delta,
            n_reps=n_reps,
            alpha=alpha,
            sigma=sigma,
            seed=rng,
        )
    return {"n": ns.astype(float), "power": powers, "delta": np.array(delta, dtype=float)}


@dataclass(frozen=True)
class MisuseIllustration:
    """Numerical contrast between statistical significance and effect size.

    Under a large mean shift and a small sample, many draws fail to reject
    H0. Under a tiny mean shift and a large sample, most draws reject H0.
    The slogans "no effect" and "important effect" do not follow from those
    p-values. The example rows are one nonsignificant small-n draw and one
    significant large-n draw from the same simulations.
    """

    small_n: int
    large_n: int
    large_effect: float
    tiny_effect: float
    n_reps: int
    share_nonsignificant_when_effect_is_large: float
    share_significant_when_effect_is_tiny: float
    example_p_small_n: float
    example_d_small_n: float
    example_p_large_n: float
    example_d_large_n: float
    wrong_small_n_reading: str
    wrong_large_n_reading: str
    corrected_reading: str


def demonstrate_pvalue_misuse(
    seed: int | np.random.Generator | None = 2026,
    n_reps: int = 400,
) -> MisuseIllustration:
    """Reproducible illustration of a common p-value misreading.

    This is a simulation, not a claim about any empirical study. Rates are
    Monte Carlo estimates; the example rows are chosen so that the wrong
    slogans could actually be uttered about those draws.
    """
    if n_reps <= 0:
        raise ValueError("n_reps must be positive")
    rng = get_rng(seed)
    small_n = 12
    large_n = 4000
    large_effect = 0.55
    tiny_effect = 0.06
    alpha = 0.05
    small_draws = rng.normal(loc=large_effect, scale=1.0, size=(n_reps, small_n))
    large_draws = rng.normal(loc=tiny_effect, scale=1.0, size=(n_reps, large_n))
    p_small = np.asarray(stats.ttest_1samp(small_draws, popmean=0.0, axis=1).pvalue, dtype=float)
    p_large = np.asarray(stats.ttest_1samp(large_draws, popmean=0.0, axis=1).pvalue, dtype=float)

    ns_idx = np.flatnonzero(p_small > alpha)
    sig_idx = np.flatnonzero(p_large < alpha)
    if ns_idx.size == 0 or sig_idx.size == 0:
        raise RuntimeError("simulation produced no example of the intended contrast")

    d_small_all = small_draws[ns_idx].mean(axis=1) / small_draws[ns_idx].std(axis=1, ddof=1)
    example_small = small_draws[ns_idx[int(np.argmax(np.abs(d_small_all)))]]
    example_large = large_draws[sig_idx[0]]

    return MisuseIllustration(
        small_n=small_n,
        large_n=large_n,
        large_effect=large_effect,
        tiny_effect=tiny_effect,
        n_reps=n_reps,
        share_nonsignificant_when_effect_is_large=float(np.mean(p_small > alpha)),
        share_significant_when_effect_is_tiny=float(np.mean(p_large < alpha)),
        example_p_small_n=one_sample_t_pvalue(example_small, mu0=0.0),
        example_d_small_n=cohens_d_one_sample(example_small, mu0=0.0),
        example_p_large_n=one_sample_t_pvalue(example_large, mu0=0.0),
        example_d_large_n=cohens_d_one_sample(example_large, mu0=0.0),
        wrong_small_n_reading=(
            "p > 0.05, therefore the effect is absent and the intervention does nothing."
        ),
        wrong_large_n_reading=(
            "p < 0.05, therefore the effect is important and should drive the decision."
        ),
        corrected_reading=(
            "The small-sample p-value is compatible with a substantial mean shift "
            "and with zero; the test is underpowered. The large-sample p-value "
            "rejects a sharp zero at a shift that may be too small to matter. "
            "Report the estimate, its interval, the sample size, and a separately "
            "justified smallest effect of interest."
        ),
    )


PVALUE_INTERPRETATION = {
    "incorrect": (
        "The p-value is the probability that the null hypothesis is true, "
        "given the data."
    ),
    "corrected": (
        "The p-value is the probability, under a specified null sampling model, "
        "of obtaining a test statistic at least as extreme as the one observed. "
        "It is not P(H0 | data)."
    ),
}
