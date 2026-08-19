"""Binary classification metrics, threshold trade-offs, and calibration.

Accuracy is (TP + TN) / n. When the two classes are unbalanced, a
classifier that ignores the rare class can still report high accuracy.
The demonstrations below use simulated labels and scores; they are not
evaluations of a production model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import LogisticRegression

from statval._rng import get_rng


@dataclass(frozen=True)
class ConfusionCounts:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def n(self) -> int:
        return self.tn + self.fp + self.fn + self.tp


def confusion_counts(y_true: ArrayLike, y_pred: ArrayLike) -> ConfusionCounts:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_pred, dtype=int).reshape(-1)
    if y.size != p.size:
        raise ValueError("y_true and y_pred must have the same length")
    if set(np.unique(y)).difference({0, 1}) or set(np.unique(p)).difference({0, 1}):
        raise ValueError("labels must be in {0, 1}")
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tp = int(np.sum((y == 1) & (p == 1)))
    return ConfusionCounts(tn=tn, fp=fp, fn=fn, tp=tp)


def metrics_from_counts(counts: ConfusionCounts) -> dict[str, float]:
    """Accuracy, precision, recall, specificity, and F1 from a 2x2 table.

    Denominators that are zero yield NaN rather than a silent 0.0, so a
    missing class is visible instead of being scored as a perfect zero.
    """
    n = counts.n
    predicted_pos = counts.tp + counts.fp
    actual_pos = counts.tp + counts.fn
    actual_neg = counts.tn + counts.fp
    precision = counts.tp / predicted_pos if predicted_pos else float("nan")
    recall = counts.tp / actual_pos if actual_pos else float("nan")
    specificity = counts.tn / actual_neg if actual_neg else float("nan")
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = float("nan")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "accuracy": (counts.tp + counts.tn) / n if n else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "prevalence": actual_pos / n if n else float("nan"),
    }


def binary_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    return metrics_from_counts(confusion_counts(y_true, y_pred))


def predict_at_threshold(scores: ArrayLike, threshold: float = 0.5) -> NDArray[np.int_]:
    s = np.asarray(scores, dtype=float).reshape(-1)
    return (s >= threshold).astype(int)


def threshold_tradeoff(
    y_true: ArrayLike,
    scores: ArrayLike,
    thresholds: ArrayLike | None = None,
) -> pd.DataFrame:
    """Precision, recall, and specificity as the decision threshold moves."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in np.asarray(thresholds, dtype=float).reshape(-1):
        pred = predict_at_threshold(scores, threshold=float(t))
        m = binary_metrics(y_true, pred)
        m["threshold"] = float(t)
        rows.append(m)
    return pd.DataFrame(rows)


def reliability_table(
    y_true: ArrayLike,
    scores: ArrayLike,
    n_bins: int = 8,
) -> pd.DataFrame:
    """Binned calibration table: mean predicted score versus observed rate."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    if y.size != s.size:
        raise ValueError("y_true and scores must have the same length")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.clip(np.digitize(s, edges, right=True) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_id == b
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": b,
                "left": float(edges[b]),
                "right": float(edges[b + 1]),
                "n": int(mask.sum()),
                "mean_score": float(s[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def imbalanced_classification_dgp(
    n: int = 2000,
    prevalence: float = 0.05,
    separation: float = 0.45,
    seed: int | np.random.Generator | None = 2026,
) -> pd.DataFrame:
    """Rare-event DGP with a weak one-dimensional signal.

    Labels are Bernoulli(prevalence). Features are Gaussian with a modest
    mean shift for the rare class. This is a simulation, not a medical
    screening study.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must lie in (0, 1)")
    rng = get_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    x = rng.normal(loc=separation * y, scale=1.0, size=n)
    return pd.DataFrame({"y": y, "x": x})


def accuracy_misleading_demo(
    n: int = 2500,
    prevalence: float = 0.05,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, dict[str, float]]:
    """High accuracy, poor recall: majority classifier versus logistic at 0.5.

    The majority classifier predicts class 0 for every row. Accuracy then
    equals one minus prevalence, while recall is identically zero. A
    default-threshold logistic fit on a weak rare-event signal typically
    remains conservative on the rare class, so accuracy stays high and
    recall stays low. That is the intended laboratory contrast.
    """
    frame = imbalanced_classification_dgp(n=n, prevalence=prevalence, seed=seed)
    y = frame["y"].to_numpy(dtype=int)
    majority = np.zeros_like(y)
    majority_metrics = binary_metrics(y, majority)

    model = LogisticRegression(random_state=0, solver="lbfgs")
    model.fit(frame[["x"]].to_numpy(dtype=float), y)
    scores = model.predict_proba(frame[["x"]].to_numpy(dtype=float))[:, 1]
    fitted = binary_metrics(y, predict_at_threshold(scores, threshold=0.5))
    fitted["mean_predicted_probability"] = float(scores.mean())
    return {
        "majority_classifier": majority_metrics,
        "logistic_threshold_0_5": fitted,
        "scores": scores,
        "y": y,
    }


def threshold_meeting_recall(
    y: ArrayLike,
    scores: ArrayLike,
    min_recall: float,
) -> float:
    """Largest threshold whose recall is at least ``min_recall``.

    This is the laboratory correction of a default 0.5 cutoff on a rare
    class: move the threshold until the recall target is met. Precision
    will typically fall. If no threshold meets the target, return the
    smallest score (classify everyone as positive).
    """
    if not 0.0 < min_recall <= 1.0:
        raise ValueError("min_recall must lie in (0, 1]")
    yv = np.asarray(y, dtype=int).reshape(-1)
    sv = np.asarray(scores, dtype=float).reshape(-1)
    if yv.size != sv.size:
        raise ValueError("y and scores must have the same length")
    candidates = np.unique(sv)
    candidates = np.sort(candidates)[::-1]
    chosen = float(sv.min()) if sv.size else 0.0
    for tau in candidates:
        m = binary_metrics(yv, predict_at_threshold(sv, threshold=float(tau)))
        if m["recall"] >= min_recall:
            chosen = float(tau)
            break
    return chosen


def recall_oriented_demo(
    n: int = 2500,
    prevalence: float = 0.05,
    min_recall: float = 0.50,
    seed: int | np.random.Generator | None = 2026,
) -> dict[str, dict[str, float] | float]:
    """Same rare-event DGP, with a threshold chosen to meet a recall floor."""
    demo = accuracy_misleading_demo(n=n, prevalence=prevalence, seed=seed)
    y = demo.pop("y")
    scores = demo.pop("scores")
    tau = threshold_meeting_recall(y, scores, min_recall=min_recall)
    oriented = binary_metrics(y, predict_at_threshold(scores, threshold=tau))
    oriented["threshold"] = tau
    demo["logistic_recall_oriented"] = oriented
    return demo
