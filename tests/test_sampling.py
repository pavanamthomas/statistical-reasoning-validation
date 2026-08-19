"""Sampling-distribution tests: LLN MSE decline and CLT location."""

from __future__ import annotations

import numpy as np

from statval.sampling import clt_standardized_means, lln_mse_path, mse_of_mean, sampling_variability


def test_lln_mse_decreases_with_n() -> None:
    mse_small = mse_of_mean(n=20, n_reps=500, loc=0.0, scale=1.0, seed=2026)
    mse_large = mse_of_mean(n=200, n_reps=500, loc=0.0, scale=1.0, seed=2027)
    assert mse_large < mse_small
    # Exact MSE is sigma^2 / n; the larger-n estimate should be nearer 0.005.
    assert mse_large < 0.02
    assert mse_small > 0.02


def test_lln_mse_path_tracks_exact_rate() -> None:
    path = lln_mse_path(n_grid=(25, 100, 400), n_reps=350, scale=2.0, seed=2026)
    relative = path["mse"] / path["exact_mse"]
    # Monte Carlo MSE should stay within a factor of two of sigma^2 / n.
    assert np.all(relative > 0.5)
    assert np.all(relative < 2.0)
    assert path["mse"][0] > path["mse"][-1]


def test_sampling_variability_se_near_exact() -> None:
    summary = sampling_variability(n=50, n_reps=600, scale=2.0, seed=2026)
    exact = 2.0 / np.sqrt(50)
    assert abs(summary.sd_of_means - exact) / exact < 0.15


def test_clt_standardized_means_unit_scale() -> None:
    z = clt_standardized_means(n=80, n_reps=500, distribution="exponential", seed=2026)
    assert abs(float(z.mean())) < 0.15
    assert abs(float(z.std(ddof=1)) - 1.0) < 0.15
