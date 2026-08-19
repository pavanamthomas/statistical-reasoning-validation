"""Deliberate regression pathologies under known DGPs."""

from __future__ import annotations

from statval.regression_pathologies import (
    influence_diagnostics,
    influential_observation_dgp,
    linear_fit_on_quadratic,
    multicollinear_dgp,
    multicollinearity_diagnostics,
    nonlinear_misspecification_dgp,
    omitted_variable_bias_study,
)


def test_omitted_variable_bias_in_expected_direction() -> None:
    study = omitted_variable_bias_study(
        n=180, n_reps=120, beta_x=2.0, beta_z=3.0, rho=0.6, seed=2026
    )
    assert study.bias_direction == "upward"
    assert study.mean_short > study.beta_x
    # Short OLS should sit nearer the omitted-variable plim than the true beta_x.
    assert abs(study.mean_short - study.plim_short) < abs(study.mean_short - study.beta_x)
    assert abs(study.mean_long_x - study.beta_x) < 0.2


def test_long_regression_is_the_omitted_variable_correction() -> None:
    study = omitted_variable_bias_study(
        n=180, n_reps=120, beta_x=2.0, beta_z=3.0, rho=0.6, seed=2026
    )
    assert abs(study.mean_long_x - study.beta_x) < abs(study.mean_short - study.beta_x)


def test_linear_fit_on_quadratic_leaves_x2_in_residuals() -> None:
    frame = nonlinear_misspecification_dgp(n=250, seed=2026)
    fit = linear_fit_on_quadratic(frame)
    assert abs(fit["corr_resid_x2"]) > 0.3


def test_influential_point_has_largest_cooks_distance() -> None:
    frame = influential_observation_dgp(n=70, seed=2026)
    diag = influence_diagnostics(frame)
    assert int(diag["argmax_cooks"]) == int(diag["n"]) - 1
    assert diag["max_cooks"] > 0.1


def test_near_duplicate_regressors_inflate_vif() -> None:
    frame = multicollinear_dgp(n=180, noise=0.05, seed=2026)
    diag = multicollinearity_diagnostics(frame)
    assert diag["vif_x1"] > 10.0
    assert diag["vif_x2"] > 10.0
    assert abs(diag["corr_x1_x2"]) > 0.95
