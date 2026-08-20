# Failures and corrections

The laboratory keeps inferential mistakes visible. A “successful” test here often means the **wrong procedure still misbehaves** under a known DGP.

| What was tried | How it failed | Diagnostic | Correction | Locked by | What remains unknown |
| --- | --- | --- | --- | --- | --- |
| Short OLS omitting a confounder correlated with `x` | Slope biased upward in the designed DGP | Compare short mean to `plim_short` and to `beta_x` | Include `z`, or state the projection parameter | `tests/test_regression_pathologies.py::test_omitted_variable_bias_in_expected_direction` | Direction depends on the sign of confounding; this DGP is one case |
| Linear fit when `y` is quadratic in `x` | Residuals still correlate with `x²` | `corr_resid_x2` | Change the mean function | `tests/test_regression_pathologies.py::test_linear_fit_on_quadratic_leaves_x2_in_residuals` | RESET vs a specific alternative |
| Quote accuracy on a 5% prevalence task with a majority classifier | Accuracy ≥ 0.90, recall = 0 | Confusion-matrix denominators | Report recall, precision, and the threshold | `tests/test_classification.py::test_accuracy_high_recall_poor_on_imbalanced_dgp` | Cost-sensitive thresholds in an application |
| Classical OLS SE under heteroskedasticity | Coverage of conventional intervals is not the same object as HC coverage | Monte Carlo in `statval.monte_carlo` | Use a robust SE or a model for the variance | `tests/test_monte_carlo.py` | Which HC variant; clustering |
| Read p > 0.05 as “no effect” | Type II error is not a proof of a zero | Power curve; misuse demo in `statval.testing` | Distinguish non-rejection from a nil effect | `tests/test_testing.py` | Equivalence tests are not implemented |
| Treat a 95% interval as P(parameter in interval \| data) = 0.95 | That is not the repeated-sampling coverage statement | Coverage simulation under a Normal mean | State the frequentist claim, or use a posterior | `tests/test_intervals.py` | Bayesian intervals are not in this package |
| Percentile bootstrap on a skewed mean | Percentile endpoints are not BCa endpoints | Jackknife acceleration and z0 | BCa interval | `tests/test_bootstrap.py::test_bca_is_not_an_alias_of_the_percentile_interval` | Other functionals; clustered bootstrap |

The prose catalogue (forty items) is `docs/statistical_error_catalogue.md`. Process: `docs/lab_process.md`.
