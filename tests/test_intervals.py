"""Monte Carlo coverage of the Student-t mean interval."""

from __future__ import annotations

from statval.intervals import mean_t_interval, simulate_mean_coverage


def test_mean_t_interval_covers_its_sample_mean() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    low, high = mean_t_interval(x, alpha=0.05)
    assert low < 2.0 < high
    assert high > low


def test_coverage_near_nominal_95() -> None:
    result = simulate_mean_coverage(n=40, n_reps=1200, alpha=0.05, loc=1.5, scale=2.0, seed=2026)
    # Monte Carlo SE at p=0.95, n_reps=1200 is about 0.0063. Allow a little more.
    assert abs(result["coverage"] - 0.95) < 0.025
    assert result["nominal"] == 0.95
    assert result["mc_se"] < 0.015
