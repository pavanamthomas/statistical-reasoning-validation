"""Hypothesis-testing properties: Type I rate, power, and the misuse demo."""

from __future__ import annotations

from statval.testing import (
    PVALUE_INTERPRETATION,
    demonstrate_pvalue_misuse,
    simulate_power,
    simulate_type_i_rate,
)


def test_type_i_rate_near_nominal() -> None:
    rate = simulate_type_i_rate(n=30, n_reps=700, alpha=0.05, seed=2026)
    # Monte Carlo SE is about sqrt(0.05*0.95/700) ≈ 0.008.
    assert 0.02 < rate < 0.09


def test_power_increases_with_n() -> None:
    low_n = simulate_power(n=20, delta=0.5, n_reps=400, sigma=1.0, seed=2026)
    high_n = simulate_power(n=80, delta=0.5, n_reps=400, sigma=1.0, seed=2027)
    assert high_n > low_n
    assert high_n > 0.7


def test_power_increases_with_effect_size() -> None:
    small = simulate_power(n=40, delta=0.2, n_reps=400, seed=2026)
    large = simulate_power(n=40, delta=0.8, n_reps=400, seed=2027)
    assert large > small


def test_pvalue_misuse_demo_contrasts_effect_and_n() -> None:
    demo = demonstrate_pvalue_misuse(seed=2026, n_reps=300)
    assert demo.small_n < demo.large_n
    assert demo.share_nonsignificant_when_effect_is_large > 0.3
    assert demo.share_significant_when_effect_is_tiny > 0.8
    assert demo.example_p_small_n > 0.05
    assert demo.example_p_large_n < 0.05
    assert abs(demo.example_d_small_n) > abs(demo.example_d_large_n)
    assert "not P(H0 | data)" in PVALUE_INTERPRETATION["corrected"]
    assert "null hypothesis is true" in PVALUE_INTERPRETATION["incorrect"]
    assert "does nothing" not in demo.corrected_reading
    assert "should drive the decision" not in demo.corrected_reading
