"""Finite-support random variables, moments, conditional probability, and Bayes.

The functions below are small enough that every numerical claim can be
checked against a closed form. Monte Carlo counterparts are included so
that a simulation check can sit next to the identity it is testing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from statval._rng import get_rng


def _as_probability_vector(values: ArrayLike, probabilities: ArrayLike | None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = np.asarray(values, dtype=float).reshape(-1)
    if probabilities is None:
        if x.size == 0:
            raise ValueError("values must be non-empty")
        p = np.full(x.size, 1.0 / x.size, dtype=float)
        return x, p
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if x.size != p.size:
        raise ValueError("values and probabilities must have the same length")
    if np.any(p < 0):
        raise ValueError("probabilities must be non-negative")
    total = float(p.sum())
    if total <= 0:
        raise ValueError("probabilities must sum to a positive number")
    if not np.isclose(total, 1.0):
        p = p / total
    return x, p


def expectation(values: ArrayLike, probabilities: ArrayLike | None = None) -> float:
    """Return E[X] for a finite-support discrete random variable.

    If ``probabilities`` is omitted, the values are treated as equally likely.
    """
    x, p = _as_probability_vector(values, probabilities)
    return float(np.dot(p, x))


def variance(values: ArrayLike, probabilities: ArrayLike | None = None) -> float:
    """Return Var(X) = E[X^2] - (E[X])^2."""
    x, p = _as_probability_vector(values, probabilities)
    mean = float(np.dot(p, x))
    second = float(np.dot(p, x * x))
    return second - mean * mean


def covariance(
    x: ArrayLike,
    y: ArrayLike,
    probabilities: ArrayLike | None = None,
) -> float:
    """Return Cov(X, Y) for paired finite-support outcomes.

    ``x`` and ``y`` are paired realisations (or paired support points) with
    common weights ``probabilities``. If weights are omitted, the pairs are
    treated as equally likely.
    """
    xa = np.asarray(x, dtype=float).reshape(-1)
    ya = np.asarray(y, dtype=float).reshape(-1)
    if xa.size != ya.size:
        raise ValueError("x and y must have the same length")
    _, p = _as_probability_vector(xa, probabilities)
    mx = float(np.dot(p, xa))
    my = float(np.dot(p, ya))
    return float(np.dot(p, (xa - mx) * (ya - my)))


def conditional_probability(joint: float, conditioning: float) -> float:
    """Return P(A | B) = P(A and B) / P(B).

    Parameters
    ----------
    joint
        P(A ∩ B).
    conditioning
        P(B), which must be strictly positive.
    """
    if conditioning <= 0.0:
        raise ValueError("conditioning probability must be positive")
    if joint < 0.0 or joint > conditioning + 1e-12:
        raise ValueError("joint probability must lie in [0, P(B)]")
    return float(joint / conditioning)


def bayes_posterior(prior: float, sensitivity: float, false_positive: float) -> float:
    """Binary Bayes update for a positive test (or other binary evidence).

    Interpreting H as the hypothesis of interest and E as the evidence,

    P(H | E) = P(E | H) P(H) / [P(E | H) P(H) + P(E | not H) P(not H)].

    Parameters
    ----------
    prior
        P(H).
    sensitivity
        P(E | H). In a diagnostic-test reading this is the true-positive rate.
    false_positive
        P(E | not H).
    """
    if not 0.0 <= prior <= 1.0:
        raise ValueError("prior must lie in [0, 1]")
    if not 0.0 <= sensitivity <= 1.0:
        raise ValueError("sensitivity must lie in [0, 1]")
    if not 0.0 <= false_positive <= 1.0:
        raise ValueError("false_positive must lie in [0, 1]")
    numerator = sensitivity * prior
    evidence = numerator + false_positive * (1.0 - prior)
    if evidence <= 0.0:
        raise ValueError("evidence probability is zero; posterior is undefined")
    return float(numerator / evidence)


def simulate_bayes_posterior(
    prior: float,
    sensitivity: float,
    false_positive: float,
    n_population: int,
    seed: int | np.random.Generator | None = 2026,
) -> float:
    """Empirical P(H | E) in a finite simulated population.

    This is a Monte Carlo check of ``bayes_posterior``, not a clinical study.
    Each unit is drawn independently: disease status from the prior, then a
    binary test from the sensitivity / false-positive rates.
    """
    if n_population <= 0:
        raise ValueError("n_population must be positive")
    rng = get_rng(seed)
    diseased = rng.random(n_population) < prior
    test_rate = np.where(diseased, sensitivity, false_positive)
    positive = rng.random(n_population) < test_rate
    n_positive = int(positive.sum())
    if n_positive == 0:
        raise RuntimeError("no positive tests in the simulated population")
    return float(diseased[positive].mean())


@dataclass(frozen=True)
class DiscreteRV:
    """A discrete random variable with finite support."""

    values: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    def __post_init__(self) -> None:
        values, probabilities = _as_probability_vector(self.values, self.probabilities)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "probabilities", probabilities)

    def expectation(self) -> float:
        return expectation(self.values, self.probabilities)

    def variance(self) -> float:
        return variance(self.values, self.probabilities)

    def std(self) -> float:
        return float(np.sqrt(self.variance()))
