"""Deliberate regression pathologies under known data-generating processes.

Each generator is a simulation. The point is to see the diagnostic
signature of a problem when the problem is known, not to certify a
model from a residual plot in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import NDArray
from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

from statval._rng import get_rng


@dataclass(frozen=True)
class OmittedVariableResult:
    n: int
    n_reps: int
    beta_x: float
    beta_z: float
    rho: float
    plim_short: float
    mean_short: float
    mean_long_x: float
    mean_long_z: float
    bias_direction: str


def omitted_variable_dgp(
    n: int,
    beta0: float = 1.0,
    beta_x: float = 2.0,
    beta_z: float = 3.0,
    rho: float = 0.6,
    seed: int | np.random.Generator | None = 2026,
) -> pd.DataFrame:
    """Y = beta0 + beta_x X + beta_z Z + e, with Corr(X, Z) = rho.

    X and Z are standardised, so the probability limit of the short OLS
    coefficient on X (omitting Z) is ``beta_x + beta_z * rho``.
    """
    if not -0.99 <= rho <= 0.99:
        raise ValueError("rho must lie in [-0.99, 0.99]")
    rng = get_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    xz = rng.multivariate_normal(mean=np.zeros(2), cov=cov, size=n)
    x = xz[:, 0]
    z = xz[:, 1]
    e = rng.normal(size=n)
    y = beta0 + beta_x * x + beta_z * z + e
    return pd.DataFrame({"y": y, "x": x, "z": z})


def fit_short_and_long(frame: pd.DataFrame) -> dict[str, float]:
    """Short OLS of y on x versus long OLS of y on x and z."""
    y = frame["y"].to_numpy(dtype=float)
    x = sm.add_constant(frame[["x"]].to_numpy(dtype=float))
    xz = sm.add_constant(frame[["x", "z"]].to_numpy(dtype=float))
    short = sm.OLS(y, x).fit()
    long = sm.OLS(y, xz).fit()
    return {
        "short_x": float(short.params[1]),
        "long_x": float(long.params[1]),
        "long_z": float(long.params[2]),
        "short_r2": float(short.rsquared),
        "long_r2": float(long.rsquared),
    }


def omitted_variable_bias_study(
    n: int = 250,
    n_reps: int = 250,
    beta_x: float = 2.0,
    beta_z: float = 3.0,
    rho: float = 0.6,
    seed: int | np.random.Generator | None = 2026,
) -> OmittedVariableResult:
    """Monte Carlo of omitted-variable bias for the short OLS slope on X."""
    rng = get_rng(seed)
    plim_short = beta_x + beta_z * rho
    short_x = np.empty(n_reps)
    long_x = np.empty(n_reps)
    long_z = np.empty(n_reps)
    for r in range(n_reps):
        frame = omitted_variable_dgp(
            n=n, beta_x=beta_x, beta_z=beta_z, rho=rho, seed=rng
        )
        fit = fit_short_and_long(frame)
        short_x[r] = fit["short_x"]
        long_x[r] = fit["long_x"]
        long_z[r] = fit["long_z"]
    mean_short = float(short_x.mean())
    if beta_z * rho > 0:
        direction = "upward"
    elif beta_z * rho < 0:
        direction = "downward"
    else:
        direction = "none"
    return OmittedVariableResult(
        n=n,
        n_reps=n_reps,
        beta_x=beta_x,
        beta_z=beta_z,
        rho=rho,
        plim_short=plim_short,
        mean_short=mean_short,
        mean_long_x=float(long_x.mean()),
        mean_long_z=float(long_z.mean()),
        bias_direction=direction,
    )


def nonlinear_misspecification_dgp(
    n: int = 200,
    seed: int | np.random.Generator | None = 2026,
) -> pd.DataFrame:
    """Y = 1 + 2 X + 0.9 X^2 + e, which a linear fit in X will miss."""
    rng = get_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=n)
    y = 1.0 + 2.0 * x + 0.9 * (x ** 2) + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"y": y, "x": x})


def linear_fit_on_quadratic(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["y"].to_numpy(dtype=float)
    x = frame["x"].to_numpy(dtype=float)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    resid = np.asarray(fit.resid, dtype=float)
    corr_resid_x2 = float(np.corrcoef(resid, x ** 2)[0, 1])
    return {
        "intercept": float(fit.params[0]),
        "slope": float(fit.params[1]),
        "r2": float(fit.rsquared),
        "corr_resid_x2": corr_resid_x2,
    }


def influential_observation_dgp(
    n: int = 80,
    seed: int | np.random.Generator | None = 2026,
) -> pd.DataFrame:
    """Linear DGP plus one distant leverage point that tilts the slope."""
    rng = get_rng(seed)
    x = rng.normal(size=n)
    y = 1.0 + 0.5 * x + rng.normal(scale=0.4, size=n)
    x = np.append(x, 8.0)
    y = np.append(y, -3.0)
    return pd.DataFrame({"y": y, "x": x})


def influence_diagnostics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["y"].to_numpy(dtype=float)
    x = sm.add_constant(frame["x"].to_numpy(dtype=float))
    fit = sm.OLS(y, x).fit()
    infl = OLSInfluence(fit)
    cooks = np.asarray(infl.cooks_distance[0], dtype=float)
    leverage = np.asarray(infl.hat_matrix_diag, dtype=float)
    return {
        "slope": float(fit.params[1]),
        "max_cooks": float(cooks.max()),
        "argmax_cooks": float(int(np.argmax(cooks))),
        "max_leverage": float(leverage.max()),
        "n": float(len(y)),
    }


def multicollinear_dgp(
    n: int = 200,
    noise: float = 0.05,
    seed: int | np.random.Generator | None = 2026,
) -> pd.DataFrame:
    """X2 is a near-copy of X1, so the design matrix is ill-conditioned."""
    rng = get_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(scale=noise, size=n)
    y = 1.0 + 2.0 * x1 + 0.5 * x2 + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def multicollinearity_diagnostics(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["y"].to_numpy(dtype=float)
    predictors = frame[["x1", "x2"]].to_numpy(dtype=float)
    design = sm.add_constant(predictors)
    fit = sm.OLS(y, design).fit()
    vif_x1 = float(variance_inflation_factor(design, 1))
    vif_x2 = float(variance_inflation_factor(design, 2))
    corr = float(np.corrcoef(frame["x1"], frame["x2"])[0, 1])
    return {
        "beta_x1": float(fit.params[1]),
        "beta_x2": float(fit.params[2]),
        "se_x1": float(fit.bse[1]),
        "se_x2": float(fit.bse[2]),
        "vif_x1": vif_x1,
        "vif_x2": vif_x2,
        "corr_x1_x2": corr,
        "r2": float(fit.rsquared),
    }


def heteroskedastic_residual_pattern(
    n: int = 200,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, float | NDArray[np.float64]]:
    """Fit OLS to a heteroskedastic DGP and return residual diagnostics."""
    rng = get_rng(seed)
    x = rng.uniform(0.2, 3.0, size=n)
    u = rng.normal(scale=0.4 * x)
    y = 0.5 + 1.2 * x + u
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    resid = np.asarray(fit.resid, dtype=float)
    corr = float(spearmanr(np.abs(resid), np.abs(x)).statistic)
    return {
        "slope": float(fit.params[1]),
        "spearman_abs_resid_abs_x": corr,
        "x": np.asarray(x, dtype=float),
        "resid": resid,
    }
