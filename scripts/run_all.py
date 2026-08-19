"""Run the laboratory demonstrations and write figures and a summary table.

All numerical results printed here are simulations or closed-form arithmetic.
They are not empirical findings about a real population.

Usage, from the repository root::

    python scripts/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from statval.bootstrap import mean_statistic, pairs_bootstrap_slope, bootstrap_percentile_interval
from statval.classification_metrics import (
    accuracy_misleading_demo,
    imbalanced_classification_dgp,
    reliability_table,
    threshold_tradeoff,
)
from statval.intervals import simulate_mean_coverage
from statval.monte_carlo import compare_ols_standard_errors, simulate_mean_estimator
from statval.plots import (
    plot_clt_histogram,
    plot_lln_mse,
    plot_power_curve,
    plot_reliability,
    plot_residual_fan,
    plot_threshold_tradeoff,
)
from statval.probability import bayes_posterior, simulate_bayes_posterior
from statval.regression_pathologies import (
    heteroskedastic_residual_pattern,
    influence_diagnostics,
    influential_observation_dgp,
    linear_fit_on_quadratic,
    multicollinear_dgp,
    multicollinearity_diagnostics,
    nonlinear_misspecification_dgp,
    omitted_variable_bias_study,
)
from statval.sampling import clt_standardized_means, lln_mse_path
from statval.testing import (
    PVALUE_INTERPRETATION,
    demonstrate_pvalue_misuse,
    power_curve,
    simulate_type_i_rate,
)


def _print_header(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _fmt_metric(value: float) -> str:
    if isinstance(value, float) and np.isnan(value):
        return "undefined"
    return f"{value:.3f}"


def main() -> None:
    fig_dir = ROOT / "outputs" / "figures"
    tab_dir = ROOT / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []

    _print_header("A. Probability: Bayes closed form versus simulation")
    prior, sens, fpr = 0.01, 0.99, 0.05
    closed = bayes_posterior(prior, sens, fpr)
    simulated = simulate_bayes_posterior(prior, sens, fpr, n_population=60_000, seed=2026)
    print(f"Prior P(H)                 = {prior}")
    print(f"P(E | H)                   = {sens}")
    print(f"P(E | not H)               = {fpr}")
    print(f"Closed-form P(H | E)       = {closed:.6f}")
    print(f"Simulated P(H | E)         = {simulated:.6f}  (finite population, n=60000)")
    print("This is a Monte Carlo check of Bayes' rule, not a clinical study.")
    rows.append({"quantity": "bayes_closed_form", "value": closed})
    rows.append({"quantity": "bayes_simulation", "value": simulated})

    _print_header("B. Sampling: law of large numbers and CLT (simulations)")
    lln = lln_mse_path(n_grid=(20, 50, 100, 200, 400), n_reps=350, scale=1.0, seed=2026)
    for n, mse, exact in zip(lln["n"], lln["mse"], lln["exact_mse"]):
        print(f"n={int(n):4d}  Monte Carlo MSE={mse:.5f}  exact sigma^2/n={exact:.5f}")
    plot_lln_mse(lln["n"], lln["mse"], lln["exact_mse"], path=fig_dir / "lln_mse.png")
    z = clt_standardized_means(n=50, n_reps=800, distribution="exponential", seed=2026)
    print(f"CLT standardised means (exponential parent, n=50): mean={z.mean():.3f}, sd={z.std(ddof=1):.3f}")
    plot_clt_histogram(z, path=fig_dir / "clt_histogram.png")
    rows.append({"quantity": "lln_mse_n20", "value": float(lln["mse"][0])})
    rows.append({"quantity": "lln_mse_n400", "value": float(lln["mse"][-1])})

    _print_header("C. Hypothesis testing: Type I, power, and a misuse illustration")
    print("Incorrect p-value reading:", PVALUE_INTERPRETATION["incorrect"])
    print("Corrected reading:       ", PVALUE_INTERPRETATION["corrected"])
    type_i = simulate_type_i_rate(n=30, n_reps=600, alpha=0.05, seed=2026)
    print(f"Simulated Type I rate of a 5% t-test (n=30, 600 reps): {type_i:.3f}")
    curve = power_curve(n_grid=(20, 40, 80, 160), delta=0.4, n_reps=350, seed=2026)
    for n, pwr in zip(curve["n"], curve["power"]):
        print(f"n={int(n):4d}  estimated power (delta=0.4) = {pwr:.3f}")
    plot_power_curve(curve["n"], curve["power"], delta=0.4, path=fig_dir / "power_curve.png")
    misuse = demonstrate_pvalue_misuse(seed=2026, n_reps=300)
    print()
    print("Misuse demonstration (simulation, not a study):")
    print(
        f"  DGP mean shift {misuse.large_effect} at n={misuse.small_n}: "
        f"{misuse.share_nonsignificant_when_effect_is_large:.3f} of "
        f"{misuse.n_reps} draws have p > 0.05"
    )
    print(
        f"  example nonsignificant draw: p={misuse.example_p_small_n:.3f}, "
        f"d={misuse.example_d_small_n:.3f}"
    )
    print(f"  wrong reading: {misuse.wrong_small_n_reading}")
    print(
        f"  DGP mean shift {misuse.tiny_effect} at n={misuse.large_n}: "
        f"{misuse.share_significant_when_effect_is_tiny:.3f} of "
        f"{misuse.n_reps} draws have p < 0.05"
    )
    print(
        f"  example significant draw: p={misuse.example_p_large_n:.3f}, "
        f"d={misuse.example_d_large_n:.3f}"
    )
    print(f"  wrong reading: {misuse.wrong_large_n_reading}")
    print(f"  corrected: {misuse.corrected_reading}")
    rows.append({"quantity": "type_i_rate", "value": type_i})
    rows.append({"quantity": "power_n160_delta0.4", "value": float(curve["power"][-1])})

    _print_header("D. Confidence intervals: Monte Carlo coverage")
    cov = simulate_mean_coverage(n=40, n_reps=1000, alpha=0.05, loc=0.0, scale=1.0, seed=2026)
    print(
        f"Student-t 95% interval, iid Normal DGP, n=40, 1000 Monte Carlo reps: "
        f"coverage={cov['coverage']:.3f} (MC SE={cov['mc_se']:.3f}), "
        f"mean width={cov['mean_width']:.3f}"
    )
    print("Coverage is a property of the procedure under this DGP, not of one realised interval.")
    rows.append({"quantity": "t_interval_coverage", "value": cov["coverage"]})

    _print_header("E. Bootstrap: mean percentile interval and OLS slope (reproducible RNG)")
    rng = np.random.default_rng(2026)
    sample = rng.normal(loc=2.0, scale=1.0, size=80)
    low, high, _ = bootstrap_percentile_interval(sample, mean_statistic, n_boot=600, seed=2026)
    print(f"Sample mean = {sample.mean():.3f}; percentile bootstrap 95% interval = ({low:.3f}, {high:.3f})")
    x = rng.normal(size=70)
    y = 1.0 + 1.5 * x + rng.normal(scale=0.6, size=70)
    slopes = pairs_bootstrap_slope(x, y, n_boot=400, seed=2026)
    print(
        f"Pairs bootstrap of OLS slope (true slope 1.5 in this DGP): "
        f"mean={np.nanmean(slopes):.3f}, sd={np.nanstd(slopes, ddof=1):.3f}"
    )
    rows.append({"quantity": "bootstrap_mean_low", "value": low})
    rows.append({"quantity": "bootstrap_mean_high", "value": high})

    _print_header("F. Monte Carlo: mean estimator and heteroskedastic OLS SEs")
    mean_mc = simulate_mean_estimator(n=50, n_reps=500, loc=1.0, scale=2.0, seed=2026)
    print(
        f"Sample mean, n=50, 500 reps, true mean=1: "
        f"bias={mean_mc.bias:.4f}, variance={mean_mc.variance:.4f}, mse={mean_mc.mse:.4f}"
    )
    se_study = compare_ols_standard_errors(n=100, n_reps=250, hetero_strength=1.6, seed=2026)
    for name in ("classical", "HC1", "HC3"):
        s = se_study[name]
        print(
            f"OLS slope under heteroskedastic DGP, {name:>9s}: "
            f"bias={s.bias:.4f}, mean SE={s.mean_se:.4f}, coverage={s.coverage:.3f}"
        )
    print(
        "HC3/classical mean-SE ratio = "
        f"{se_study['mean_se_ratio_hc3_to_classical']:.3f} (simulation, not a theorem)"
    )
    fan = heteroskedastic_residual_pattern(n=220, seed=2026)
    plot_residual_fan(fan["x"], fan["resid"], path=fig_dir / "hetero_residuals.png")
    rows.append({"quantity": "ols_classical_coverage", "value": se_study["classical"].coverage})
    rows.append({"quantity": "ols_hc3_coverage", "value": se_study["HC3"].coverage})

    _print_header("G. Regression pathologies (deliberate DGPs)")
    ovb = omitted_variable_bias_study(n=200, n_reps=200, beta_x=2.0, beta_z=3.0, rho=0.6, seed=2026)
    print(
        f"Omitted-variable bias: true beta_x={ovb.beta_x}, plim short={ovb.plim_short:.3f}, "
        f"mean short OLS={ovb.mean_short:.3f}, mean long OLS on x={ovb.mean_long_x:.3f} "
        f"(bias direction: {ovb.bias_direction})"
    )
    nl = linear_fit_on_quadratic(nonlinear_misspecification_dgp(n=220, seed=2026))
    print(f"Linear fit on a quadratic DGP: corr(residual, x^2) = {nl['corr_resid_x2']:.3f}")
    infl = influence_diagnostics(influential_observation_dgp(n=80, seed=2026))
    print(
        f"Influential-point DGP: max Cook's distance = {infl['max_cooks']:.3f} "
        f"at observation {int(infl['argmax_cooks'])} of {int(infl['n'])}"
    )
    vif = multicollinearity_diagnostics(multicollinear_dgp(n=200, noise=0.05, seed=2026))
    print(
        f"Near-duplicate regressors: corr(x1,x2)={vif['corr_x1_x2']:.3f}, "
        f"VIF x1={vif['vif_x1']:.1f}, VIF x2={vif['vif_x2']:.1f}"
    )
    rows.append({"quantity": "ovb_mean_short", "value": ovb.mean_short})
    rows.append({"quantity": "ovb_plim_short", "value": ovb.plim_short})

    _print_header("H. Classification: accuracy can mislead on an imbalanced DGP")
    demo = accuracy_misleading_demo(n=2500, prevalence=0.05, seed=2026)
    maj = demo["majority_classifier"]
    logi = demo["logistic_threshold_0_5"]
    print(
        f"Majority classifier: accuracy={_fmt_metric(maj['accuracy'])}, "
        f"recall={_fmt_metric(maj['recall'])}, precision={_fmt_metric(maj['precision'])}"
    )
    print(
        f"Logistic at threshold 0.5: accuracy={_fmt_metric(logi['accuracy'])}, "
        f"recall={_fmt_metric(logi['recall'])}, precision={_fmt_metric(logi['precision'])}"
    )
    frame = imbalanced_classification_dgp(n=2500, prevalence=0.05, seed=2026)
    model = LogisticRegression(random_state=0, solver="lbfgs")
    xmat = frame[["x"]].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=int)
    model.fit(xmat, y)
    scores = model.predict_proba(xmat)[:, 1]
    trade = threshold_tradeoff(y, scores)
    plot_threshold_tradeoff(
        trade["threshold"],
        trade["precision"],
        trade["recall"],
        trade["specificity"],
        path=fig_dir / "threshold_tradeoff.png",
    )
    rel = reliability_table(y, scores, n_bins=6)
    plot_reliability(rel["mean_score"], rel["observed_rate"], path=fig_dir / "calibration.png")
    print("Threshold-trade-off and reliability figures written. Scores here are in-sample;")
    print("they illustrate metrics, not a claim of out-of-sample performance.")
    rows.append({"quantity": "majority_accuracy", "value": maj["accuracy"]})
    rows.append({"quantity": "majority_recall", "value": maj["recall"]})
    rows.append({"quantity": "logistic_accuracy", "value": logi["accuracy"]})
    rows.append({"quantity": "logistic_recall", "value": logi["recall"]})

    summary = pd.DataFrame(rows)
    out_csv = tab_dir / "run_summary.csv"
    summary.to_csv(out_csv, index=False)
    print()
    print(f"Wrote {out_csv.relative_to(ROOT)}")
    print(f"Wrote figures under {fig_dir.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
