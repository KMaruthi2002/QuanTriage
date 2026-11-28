"""Tests for the clinical evaluation helpers (pure NumPy / scikit-learn, no quantum simulation)."""

import numpy as np
import pytest

from qml_oncology.evaluation import (
    compute_metrics,
    cost_sensitive_threshold,
    selective_prediction,
)


def test_compute_metrics_confusion_counts():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.2, 0.1, 0.6, 0.3])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["sensitivity_recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)


def test_compute_metrics_threshold_trades_sensitivity_for_specificity():
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.7, 0.4, 0.45, 0.1])
    strict = compute_metrics(y_true, y_prob, threshold=0.6)
    lenient = compute_metrics(y_true, y_prob, threshold=0.3)
    assert lenient["sensitivity_recall"] > strict["sensitivity_recall"]
    assert lenient["specificity"] < strict["specificity"]


def test_compute_metrics_handles_single_class_predictions():
    y_true = np.array([1, 1, 0, 0])
    m = compute_metrics(y_true, np.zeros(4), threshold=0.5)
    assert m["sensitivity_recall"] == 0.0
    assert m["precision"] == 0.0
    assert m["f1"] == 0.0


def test_cost_sensitive_threshold_prefers_catching_cancers():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.6, 0.3, 0.5, 0.4, 0.2, 0.1, 0.05])
    balanced = cost_sensitive_threshold(y_true, y_prob, cost_ratio=1.0)
    screening = cost_sensitive_threshold(y_true, y_prob, cost_ratio=50.0)
    assert screening <= balanced
    # at the screening operating point every cancer is caught
    assert compute_metrics(y_true, y_prob, screening)["sensitivity_recall"] == 1.0


def test_selective_prediction_abstains_on_uncertain_cases():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.99, 0.01, 0.55, 0.45])  # last two are low confidence
    r = selective_prediction(y_true, y_prob, confidence=0.85)
    assert r["n_total"] == 4
    assert r["n_referred_to_doctor"] == 2
    assert r["coverage"] == pytest.approx(0.5)
    assert r["accuracy_on_accepted"] == 1.0


def test_selective_prediction_curve_is_monotone_in_coverage():
    rng = np.random.default_rng(0)
    y_prob = rng.uniform(size=200)
    y_true = (y_prob > 0.5).astype(int)
    cov = selective_prediction(y_true, y_prob)["curve"]["coverage"]
    assert all(a >= b for a, b in zip(cov, cov[1:]))
    assert cov[0] == 1.0


def test_selective_prediction_nothing_accepted():
    r = selective_prediction(np.array([1, 0]), np.array([0.5, 0.5]), confidence=0.99)
    assert r["coverage"] == 0.0
    assert r["accuracy_on_accepted"] == 0.0
