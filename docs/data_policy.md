# Data policy

This repository is a statistical laboratory. It does not ship observational
microdata, survey extracts, or proprietary files.

## What is used

All numerical illustrations are **simulated**. Data-generating processes are
written in `src/statval/` and called from `scripts/run_all.py`, the tests, and
the notebook. Randomness is controlled through `numpy.random.Generator` with
documented seeds (default `2026` unless a test uses a second seed to keep two
arms independent).

No file in `data/` is required. No download script is required.

## What is not claimed

Simulated coverage, bias, power, and classification metrics describe the
sampling behaviour of a procedure under a known DGP. They are not estimates
for a real population, a published empirical study, or a deployed model.

## Regeneration

Figures and tables under `outputs/` are disposable. They are written by
`python scripts/run_all.py` and are ignored by git except for `.gitkeep`
placeholders. A clean clone plus the commands in the README regenerates them.

## Third-party code

The package depends on NumPy, pandas, SciPy, statsmodels, scikit-learn, and
matplotlib under their respective licences. This repository does not copy
textbook prose, exam questions, or copyrighted worked examples into `docs/`.
