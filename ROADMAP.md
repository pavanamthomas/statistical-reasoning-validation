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

## Open (issues)

1. Coverage studies use a Normal mean or the stated OLS DGP. Bootstrap percentile intervals for the median, or BCa, are not implemented.
2. Multiple-testing adjustments are discussed in the catalogue and not implemented as a simulation module.
3. Survey weights, clustered dependence beyond the OLS hetero DGP, and missing-data mechanisms are out of scope.
4. The error catalogue can grow; new entries need an incorrect claim, a reason it fails, a correction, and an example. Filler entries are not useful.

## Explicitly not in scope

- Treating Monte Carlo coverage under a DGP as a warranty for an observational study.
- A single “quality score” for statistical arguments (that work lives in the evaluation laboratory).
- Invented empirical findings.

Close an issue only with a test or a catalogue/limitation sentence.
