"""Monte Carlo studies of estimator bias, variance, and interval coverage.

All routines below are simulations. They describe the sampling behaviour
of an estimator under a known data-generating process, which is available
in a laboratory and is not available in an observational study.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from numpy.typing import NDArray

from statval._rng import get_rng


@dataclass(frozen=True)
class MonteCarloSummary:
    """Monte Carlo summary for a scalar estimator."""

    truth: float
    n: int
    n_reps: int
    mean: float
    bias: float
    variance: float
    mse: float
    coverage: float | None
    mean_se: float | None


def _ols_slope_and_se(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    cov_type: str,
) -> tuple[float, float, tuple[float, float]]:
    design = sm.add_constant(x)
    if cov_type == "classical":
        fit = sm.OLS(y, design).fit()
    else:
        fit = sm.OLS(y, design).fit(cov_type=cov_type)
    slope = float(fit.params[1])
    se = float(fit.bse[1])
    ci = fit.conf_int(alpha=0.05)
    interval = (float(ci[1, 0]), float(ci[1, 1]))
    return slope, se, interval


def simulate_mean_estimator(
    n: int,
    n_reps: int = 800,
    loc: float = 0.0,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> MonteCarloSummary:
    """Bias, variance, and MSE of the sample mean under iid normality."""
    rng = get_rng(seed)
    draws = rng.normal(loc=loc, scale=scale, size=(n_reps, n))
    estimates = draws.mean(axis=1)
    mean = float(estimates.mean())
    var = float(estimates.var(ddof=1))
    mse = float(np.mean((estimates - loc) ** 2))
    return MonteCarloSummary(
        truth=loc,
        n=n,
        n_reps=n_reps,
        mean=mean,
        bias=mean - loc,
        variance=var,
        mse=mse,
        coverage=None,
        mean_se=None,
    )


def hetero_regression_dgp(
    n: int,
    beta0: float = 1.0,
    beta1: float = 2.0,
    hetero_strength: float = 1.5,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simple linear DGP with variance increasing in |X|.

    Y = beta0 + beta1 X + u,  u | X ~ N(0, (1 + hetero_strength |X|)^2).
    """
    rng = get_rng(seed)
    x = rng.normal(size=n)
    scale = 1.0 + hetero_strength * np.abs(x)
    u = rng.normal(scale=scale)
    y = beta0 + beta1 * x + u
    return x, y


def homo_regression_dgp(
    n: int,
    beta0: float = 1.0,
    beta1: float = 2.0,
    sigma: float = 1.0,
    seed: int | np.random.Generator | None = 2026,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = get_rng(seed)
    x = rng.normal(size=n)
    y = beta0 + beta1 * x + rng.normal(scale=sigma, size=n)
    return x, y


def compare_ols_standard_errors(
    n: int = 120,
    n_reps: int = 400,
    hetero_strength: float = 1.5,
    beta1: float = 2.0,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, MonteCarloSummary | float]:
    """Coverage of classical, HC1, and HC3 intervals under heteroskedasticity.

    This is a simulation. Under the heteroskedastic DGP, conventional OLS
    standard errors are the wrong asymptotic variance, so Wald coverage
    need not match the nominal 95%. HC1 and HC3 are White-type estimators
    (MacKinnon–White finite-sample variants). They are not guaranteed to
    restore exact finite-sample coverage; the comparison is empirical.
    """
    rng = get_rng(seed)
    names = ("classical", "HC1", "HC3")
    estimates = {name: np.empty(n_reps) for name in names}
    ses = {name: np.empty(n_reps) for name in names}
    covers = {name: np.empty(n_reps, dtype=bool) for name in names}

    for r in range(n_reps):
        x, y = hetero_regression_dgp(
            n=n, beta1=beta1, hetero_strength=hetero_strength, seed=rng
        )
        for name in names:
            cov_type = "classical" if name == "classical" else name
            slope, se, interval = _ols_slope_and_se(x, y, cov_type=cov_type)
            estimates[name][r] = slope
            ses[name][r] = se
            covers[name][r] = interval[0] <= beta1 <= interval[1]

    summaries: dict[str, MonteCarloSummary | float] = {}
    for name in names:
        mean = float(estimates[name].mean())
        var = float(estimates[name].var(ddof=1))
        summaries[name] = MonteCarloSummary(
            truth=beta1,
            n=n,
            n_reps=n_reps,
            mean=mean,
            bias=mean - beta1,
            variance=var,
            mse=float(np.mean((estimates[name] - beta1) ** 2)),
            coverage=float(covers[name].mean()),
            mean_se=float(ses[name].mean()),
        )
    summaries["mean_se_ratio_hc3_to_classical"] = float(
        ses["HC3"].mean() / ses["classical"].mean()
    )
    return summaries


def one_sample_se_contrast(
    n: int = 200,
    hetero_strength: float = 1.5,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, float]:
    """Classical versus robust standard errors on a single heteroskedastic sample."""
    x, y = hetero_regression_dgp(n=n, hetero_strength=hetero_strength, seed=seed)
    classical_slope, classical_se, _ = _ols_slope_and_se(x, y, cov_type="classical")
    _, hc1_se, _ = _ols_slope_and_se(x, y, cov_type="HC1")
    _, hc3_se, _ = _ols_slope_and_se(x, y, cov_type="HC3")
    return {
        "slope": classical_slope,
        "classical_se": classical_se,
        "hc1_se": hc1_se,
        "hc3_se": hc3_se,
    }
