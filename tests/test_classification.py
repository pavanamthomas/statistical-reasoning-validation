"""Classification metrics and the accuracy-versus-recall contrast."""

from __future__ import annotations

import numpy as np

from statval.classification_metrics import (
    accuracy_misleading_demo,
    binary_metrics,
    confusion_counts,
    metrics_from_counts,
    recall_oriented_demo,
    threshold_tradeoff,
)


def test_metrics_from_known_confusion_table() -> None:
    # TN=90, FP=10, FN=30, TP=70  => n=200
    counts = confusion_counts(
        y_true=[0] * 100 + [1] * 100,
        y_pred=[0] * 90 + [1] * 10 + [0] * 30 + [1] * 70,
    )
    assert counts.tn == 90
    assert counts.fp == 10
    assert counts.fn == 30
    assert counts.tp == 70
    m = metrics_from_counts(counts)
    assert abs(m["accuracy"] - 160 / 200) < 1e-12
    assert abs(m["precision"] - 70 / 80) < 1e-12
    assert abs(m["recall"] - 70 / 100) < 1e-12
    assert abs(m["specificity"] - 90 / 100) < 1e-12


def test_accuracy_high_recall_poor_on_imbalanced_dgp() -> None:
    demo = accuracy_misleading_demo(n=2500, prevalence=0.05, seed=2026)
    majority = demo["majority_classifier"]
    fitted = demo["logistic_threshold_0_5"]
    assert majority["accuracy"] >= 0.90
    assert majority["recall"] == 0.0
    assert fitted["accuracy"] > 0.85
    assert fitted["recall"] < 0.35
    assert fitted["accuracy"] > fitted["recall"]


def test_recall_oriented_threshold_raises_recall_on_the_same_dgp() -> None:
    demo = recall_oriented_demo(n=2500, prevalence=0.05, min_recall=0.50, seed=2026)
    majority = demo["majority_classifier"]
    default = demo["logistic_threshold_0_5"]
    oriented = demo["logistic_recall_oriented"]
    assert majority["recall"] == 0.0
    assert oriented["recall"] >= 0.50
    assert oriented["recall"] > default["recall"]


def test_threshold_tradeoff_moves_recall() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.45, 0.7, 0.9])
    table = threshold_tradeoff(y, scores, thresholds=[0.2, 0.8])
    recall_at_low = float(table.loc[table["threshold"] == 0.2, "recall"].iloc[0])
    recall_at_high = float(table.loc[table["threshold"] == 0.8, "recall"].iloc[0])
    assert recall_at_low >= recall_at_high


def test_zero_predicted_positives_precision_is_nan() -> None:
    m = binary_metrics([0, 0, 1, 1], [0, 0, 0, 0])
    assert m["recall"] == 0.0
    assert np.isnan(m["precision"])
