"""Tests for probability identities and the Bayes closed-form check."""

from __future__ import annotations

import numpy as np

from statval.probability import (
    DiscreteRV,
    bayes_posterior,
    conditional_probability,
    covariance,
    expectation,
    simulate_bayes_posterior,
    variance,
)


def test_expectation_and_variance_bernoulli() -> None:
    p = 0.3
    rv = DiscreteRV(values=np.array([0.0, 1.0]), probabilities=np.array([1.0 - p, p]))
    assert abs(rv.expectation() - p) < 1e-12
    assert abs(rv.variance() - p * (1.0 - p)) < 1e-12


def test_covariance_identical_copies_equals_variance() -> None:
    values = np.array([1.0, 2.0, 4.0])
    weights = np.array([0.2, 0.5, 0.3])
    assert abs(covariance(values, values, weights) - variance(values, weights)) < 1e-12


def test_conditional_probability_two_by_two() -> None:
    # P(A and B) = 0.12, P(B) = 0.40 => P(A|B) = 0.30
    assert abs(conditional_probability(0.12, 0.40) - 0.30) < 1e-12


def test_bayes_posterior_matches_closed_form() -> None:
    prior = 0.01
    sensitivity = 0.99
    false_positive = 0.05
    numerator = sensitivity * prior
    evidence = numerator + false_positive * (1.0 - prior)
    expected = numerator / evidence
    computed = bayes_posterior(prior, sensitivity, false_positive)
    assert abs(computed - expected) < 1e-15
    # The numerical example used throughout the lab notes.
    assert abs(computed - 0.0099 / 0.0594) < 1e-12


def test_bayes_simulation_tracks_closed_form() -> None:
    prior = 0.01
    sensitivity = 0.99
    false_positive = 0.05
    analytic = bayes_posterior(prior, sensitivity, false_positive)
    simulated = simulate_bayes_posterior(
        prior,
        sensitivity,
        false_positive,
        n_population=80_000,
        seed=2026,
    )
    assert abs(simulated - analytic) < 0.015


def test_expectation_equal_weights_is_mean() -> None:
    x = np.array([2.0, 4.0, 6.0])
    assert abs(expectation(x) - 4.0) < 1e-12
