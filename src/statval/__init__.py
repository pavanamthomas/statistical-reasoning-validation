"""Statistical reasoning and validation laboratory.

The public functions are small enough to be checked: closed forms against
arithmetic, estimators against known DGPs, and interval procedures against
Monte Carlo coverage. Nothing in this package is an empirical finding
about a real population.
"""

from statval.bootstrap import (
    bootstrap_bca_interval,
    bootstrap_percentile_interval,
    bootstrap_replicates,
    mean_statistic,
    median_statistic,
    pairs_bootstrap_slope,
)
from statval.classification_metrics import (
    accuracy_misleading_demo,
    binary_metrics,
    confusion_counts,
    metrics_from_counts,
    threshold_tradeoff,
)
from statval.intervals import mean_t_interval, simulate_mean_coverage
from statval.monte_carlo import compare_ols_standard_errors, simulate_mean_estimator
from statval.probability import (
    DiscreteRV,
    bayes_posterior,
    conditional_probability,
    covariance,
    expectation,
    simulate_bayes_posterior,
    variance,
)
from statval.regression_pathologies import omitted_variable_bias_study
from statval.sampling import lln_mse_path, mse_of_mean, sample_means
from statval.testing import (
    demonstrate_pvalue_misuse,
    simulate_power,
    simulate_type_i_rate,
)

__version__ = "0.1.0"

__all__ = [
    "DiscreteRV",
    "accuracy_misleading_demo",
    "bayes_posterior",
    "binary_metrics",
    "bootstrap_bca_interval",
    "bootstrap_percentile_interval",
    "bootstrap_replicates",
    "compare_ols_standard_errors",
    "conditional_probability",
    "confusion_counts",
    "covariance",
    "demonstrate_pvalue_misuse",
    "expectation",
    "lln_mse_path",
    "mean_statistic",
    "mean_t_interval",
    "median_statistic",
    "metrics_from_counts",
    "mse_of_mean",
    "omitted_variable_bias_study",
    "pairs_bootstrap_slope",
    "sample_means",
    "simulate_bayes_posterior",
    "simulate_mean_coverage",
    "simulate_mean_estimator",
    "simulate_power",
    "simulate_type_i_rate",
    "threshold_tradeoff",
    "variance",
]
