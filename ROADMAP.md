# Roadmap

Current as of August 2026.

## In scope now

- Probability identities, LLN/CLT simulations, tests and power, t-interval coverage, bootstrap, OLS pathologies, classification metrics on an imbalanced DGP.
- Forty-item error catalogue: `docs/statistical_error_catalogue.md`.
- CI: `python -m pytest` and `python scripts/run_all.py`.

## Failures that are part of the design

- Short OLS biased in the expected direction under omitted-variable confounding.
- Majority-class accuracy high with recall zero on a rare-event DGP.
- Classical OLS standard errors mis-covering under heteroskedasticity relative to HC1/HC3 in the Monte Carlo.

Details: `docs/failures_and_corrections.md`.

## Remaining bounds

Issues #3 and #4 were closed after percentile intervals for the median and
a Bonferroni FWER simulation were added. Still unimplemented:

1. BCa bootstrap intervals are not implemented; the median uses a percentile interval
   ([issue #5](https://github.com/pavanamthomas/statistical-reasoning-validation/issues/5)).
2. Survey weights and clustered dependence beyond the OLS hetero DGP remain out of scope.

## Explicitly not in scope

- Treating Monte Carlo coverage under a DGP as a warranty for an observational study.
- A single “quality score” for statistical arguments (that work lives in the evaluation laboratory).
- Invented empirical findings.

Close an issue only with a test or a catalogue/limitation sentence.
