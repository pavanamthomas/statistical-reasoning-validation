# Roadmap

Simulation and catalogue limits remaining after the closed Type I / coverage issues (August 2026).

## In scope now

- Probability identities, LLN/CLT simulations, tests and power, t-interval coverage, percentile and BCa bootstrap, OLS pathologies, classification metrics on an imbalanced DGP.
- Forty-item error catalogue: `docs/statistical_error_catalogue.md`.
- CI: `python -m pytest` and `python scripts/run_all.py`.

## Failures that are part of the design

- Short OLS biased in the expected direction under omitted-variable confounding.
- Majority-class accuracy high with recall zero on a rare-event DGP.
- Classical OLS standard errors mis-covering under heteroskedasticity relative to HC1/HC3 in the Monte Carlo.

Details: `docs/failures_and_corrections.md`.

## Remaining bounds

Issues #3–#5 were closed after percentile intervals for the median, a
Bonferroni FWER simulation, and BCa intervals for the mean. Still unimplemented:

1. BCa is implemented for iid scalar statistics. The median still uses a percentile interval.
2. Survey weights and clustered dependence beyond the OLS hetero DGP remain out of scope.

## Explicitly not in scope

- Treating Monte Carlo coverage under a DGP as a warranty for an observational study.
- A single “quality score” for statistical arguments (that work lives in the evaluation laboratory).
- Invented empirical findings.

Close an issue only with a test or a catalogue/limitation sentence.
