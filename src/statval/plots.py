"""Laboratory figures: labelled, uncluttered, and regenerable from scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def apply_lab_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, path: Path | str | None) -> plt.Figure:
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
    return fig


def plot_lln_mse(
    n: ArrayLike,
    mse: ArrayLike,
    exact_mse: ArrayLike | None = None,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    n_arr = np.asarray(n, dtype=float)
    ax.plot(n_arr, np.asarray(mse, dtype=float), marker="o", color="#1f4e79", label="Monte Carlo MSE")
    if exact_mse is not None:
        ax.plot(
            n_arr,
            np.asarray(exact_mse, dtype=float),
            color="#9c2a2a",
            linestyle="--",
            label=r"exact $\sigma^2 / n$",
        )
    ax.set_xlabel("sample size n")
    ax.set_ylabel("MSE of the sample mean")
    ax.set_title("Law of large numbers: MSE declines with n (simulation)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_clt_histogram(
    standardized: ArrayLike,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    z = np.asarray(standardized, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.hist(z, bins=30, density=True, color="#4a6fa5", edgecolor="white", label="standardised means")
    grid = np.linspace(z.min(), z.max(), 200)
    ax.plot(grid, stats.norm.pdf(grid), color="#9c2a2a", label="N(0, 1) density")
    ax.set_xlabel(r"$\sqrt{n}\,(\bar{X}_n - \mu) / \sigma$")
    ax.set_ylabel("density")
    ax.set_title("Central limit theorem: finite-n sampling distribution (simulation)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_power_curve(
    n: ArrayLike,
    power: ArrayLike,
    delta: float,
    alpha: float = 0.05,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(np.asarray(n, dtype=float), np.asarray(power, dtype=float), marker="o", color="#1f4e79")
    ax.axhline(alpha, color="#888888", linestyle=":", label=f"nominal Type I rate {alpha:.2f}")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("sample size n")
    ax.set_ylabel("estimated power")
    ax.set_title(f"Power of a two-sided t-test, true mean shift = {delta:g} (simulation)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_threshold_tradeoff(
    thresholds: ArrayLike,
    precision: ArrayLike,
    recall: ArrayLike,
    specificity: ArrayLike,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    t = np.asarray(thresholds, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(t, np.asarray(precision, dtype=float), label="precision", color="#1f4e79")
    ax.plot(t, np.asarray(recall, dtype=float), label="recall", color="#9c2a2a")
    ax.plot(t, np.asarray(specificity, dtype=float), label="specificity", color="#2a7a4d")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("metric")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Threshold trade-offs on a simulated rare-event task")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_reliability(
    mean_score: ArrayLike,
    observed_rate: ArrayLike,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ms = np.asarray(mean_score, dtype=float)
    obs = np.asarray(observed_rate, dtype=float)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", label="perfect calibration")
    ax.scatter(ms, obs, color="#1f4e79", zorder=3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed event rate")
    ax.set_title("Reliability diagram (simulation)")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_residual_fan(
    x: ArrayLike,
    resid: ArrayLike,
    path: Path | str | None = None,
) -> plt.Figure:
    apply_lab_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter(np.asarray(x, dtype=float), np.asarray(resid, dtype=float), s=12, alpha=0.7, color="#1f4e79")
    ax.axhline(0.0, color="#888888", linewidth=1.0)
    ax.set_xlabel("x")
    ax.set_ylabel("OLS residual")
    ax.set_title("Heteroskedastic DGP: residual spread grows with x (simulation)")
    fig.tight_layout()
    return _save(fig, path)
