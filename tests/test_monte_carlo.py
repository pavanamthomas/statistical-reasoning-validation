"""Monte Carlo estimator summaries and heteroskedastic SE comparison."""

from __future__ import annotations

from statval.monte_carlo import (
    compare_ols_standard_errors,
    one_sample_se_contrast,
    simulate_mean_estimator,
)


def test_sample_mean_bias_near_zero() -> None:
    summary = simulate_mean_estimator(n=40, n_reps=500, loc=2.0, scale=1.0, seed=2026)
    assert abs(summary.bias) < 0.05
    assert summary.mse < summary.variance + summary.bias**2 + 1e-12


def test_robust_se_differ_from_classical_under_hetero() -> None:
    contrast = one_sample_se_contrast(n=220, hetero_strength=1.8, seed=2026)
    assert contrast["classical_se"] != contrast["hc1_se"]
    assert contrast["classical_se"] != contrast["hc3_se"]
    assert contrast["hc3_se"] > contrast["classical_se"]


def test_hc3_mean_se_exceeds_classical_under_hetero() -> None:
    result = compare_ols_standard_errors(n=100, n_reps=80, hetero_strength=1.8, seed=2026)
    classical = result["classical"]
    hc3 = result["HC3"]
    assert hc3.mean_se is not None and classical.mean_se is not None
    assert hc3.mean_se > classical.mean_se
    ratio = result["mean_se_ratio_hc3_to_classical"]
    assert ratio > 1.0
