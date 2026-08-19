"""Family-wise error under multiple independent true nulls.

Unadjusted testing at level alpha inflates the probability of at least
one false rejection. Bonferroni uses alpha / m. This is a simulation of
that arithmetic, not a complete multiple-testing methodology.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from statval._rng import get_rng


def simulate_family_wise_error(
    m: int,
    n: int,
    *,
    alpha: float = 0.05,
    n_reps: int = 400,
    method: str = "unadjusted",
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, float]:
    """Estimate FWER when all m tests are true null one-sample t-tests."""

    if m < 1 or n < 3:
        raise ValueError("need m >= 1 and n >= 3")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if method not in {"unadjusted", "bonferroni"}:
        raise ValueError("method must be 'unadjusted' or 'bonferroni'")
    rng = get_rng(seed)
    cutoff = alpha if method == "unadjusted" else alpha / float(m)
    rejections = 0
    for _ in range(n_reps):
        any_reject = False
        for _j in range(m):
            x = rng.normal(loc=0.0, scale=1.0, size=n)
            p = float(stats.ttest_1samp(x, popmean=0.0).pvalue)
            if p < cutoff:
                any_reject = True
                break
        if any_reject:
            rejections += 1
    return {
        "m": float(m),
        "alpha": float(alpha),
        "cutoff": float(cutoff),
        "n_reps": float(n_reps),
        "fwer": float(rejections / n_reps),
        "method": method,
    }
