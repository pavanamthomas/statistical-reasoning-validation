"""Bootstrap reproducibility and a pairs-bootstrap slope check."""

from __future__ import annotations

import numpy as np

from statval.bootstrap import (
    bootstrap_bca_interval,
    bootstrap_percentile_interval,
    bootstrap_replicates,
    mean_statistic,
    median_statistic,
    pairs_bootstrap_slope,
)
from statval.intervals import interval_covers


def test_bootstrap_is_deterministic_with_seed() -> None:
    sample = np.array([1.0, 2.0, 3.5, 4.0, 7.2, 0.5, 9.1])
    a = bootstrap_replicates(sample, mean_statistic, n_boot=200, seed=2026)
    b = bootstrap_replicates(sample, mean_statistic, n_boot=200, seed=2026)
    c = bootstrap_replicates(sample, mean_statistic, n_boot=200, seed=7)
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_percentile_interval_contains_sample_mean() -> None:
    rng = np.random.default_rng(2026)
    sample = rng.normal(loc=3.0, scale=1.0, size=80)
    low, high, replicates = bootstrap_percentile_interval(
        sample, mean_statistic, n_boot=400, alpha=0.05, seed=2026
    )
    assert low < float(sample.mean()) < high
    assert replicates.size == 400


def test_pairs_bootstrap_slope_reproducible_and_centred() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=60)
    y = 0.5 + 1.7 * x + rng.normal(scale=0.4, size=60)
    s1 = pairs_bootstrap_slope(x, y, n_boot=150, seed=2026)
    s2 = pairs_bootstrap_slope(x, y, n_boot=150, seed=2026)
    assert np.allclose(s1, s2, equal_nan=True)
    assert abs(float(np.nanmean(s1)) - 1.7) < 0.2


def test_percentile_interval_for_the_median_covers_a_normal_median() -> None:
    rng = np.random.default_rng(2026)
    n_reps = 80
    hits = 0
    for i in range(n_reps):
        sample = rng.normal(loc=2.0, scale=1.0, size=60)
        low, high, _ = bootstrap_percentile_interval(
            sample, median_statistic, n_boot=250, alpha=0.05, seed=1000 + i
        )
        if interval_covers((low, high), 2.0):
            hits += 1
    coverage = hits / n_reps
    assert abs(coverage - 0.95) < 0.12


def test_bca_is_not_an_alias_of_the_percentile_interval() -> None:
    rng = np.random.default_rng(2026)
    sample = rng.exponential(scale=2.0, size=50)
    plow, phigh, preps = bootstrap_percentile_interval(
        sample, mean_statistic, n_boot=400, alpha=0.05, seed=2026
    )
    blow, bhigh, meta = bootstrap_bca_interval(
        sample, mean_statistic, n_boot=400, alpha=0.05, seed=2026
    )
    assert meta["acceleration"] != 0.0 or abs(meta["z0"]) > 1e-6
    assert (plow, phigh) != (blow, bhigh)
    assert preps.size == 400
    assert blow < bhigh


def test_bca_mean_coverage_on_an_exponential_dgp() -> None:
    rng = np.random.default_rng(11)
    n_reps = 40
    hits = 0
    truth = 2.0
    for i in range(n_reps):
        sample = rng.exponential(scale=truth, size=40)
        low, high, _ = bootstrap_bca_interval(
            sample, mean_statistic, n_boot=250, alpha=0.05, seed=2000 + i
        )
        if interval_covers((low, high), truth):
            hits += 1
    coverage = hits / n_reps
    # Monte Carlo SE at 40 draws is about 0.08. This is not a warranty for
    # other functionals.
    assert abs(coverage - 0.95) < 0.20
