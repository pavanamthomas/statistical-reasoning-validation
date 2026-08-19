"""Family-wise error simulation."""

from __future__ import annotations

from statval.multiple_testing import simulate_family_wise_error


def test_bonferroni_cuts_unadjusted_family_wise_error() -> None:
    unadj = simulate_family_wise_error(
        m=10, n=40, alpha=0.05, n_reps=250, method="unadjusted", seed=2026
    )
    bonf = simulate_family_wise_error(
        m=10, n=40, alpha=0.05, n_reps=250, method="bonferroni", seed=2026
    )
    assert unadj["fwer"] > 0.15
    assert bonf["fwer"] < unadj["fwer"]
    assert bonf["fwer"] < 0.12
    assert abs(bonf["cutoff"] - 0.005) < 1e-12
