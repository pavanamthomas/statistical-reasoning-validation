"""Bootstrap reproducibility and a pairs-bootstrap slope check."""

from __future__ import annotations

import numpy as np

from statval.bootstrap import (
    bootstrap_percentile_interval,
    bootstrap_replicates,
    mean_statistic,
    pairs_bootstrap_slope,
)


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
