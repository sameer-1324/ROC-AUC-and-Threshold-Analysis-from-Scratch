import numpy as np
import pytest

from model_from_scratch import (
    confusion_matrix_at_threshold,
    threshold_metrics,
    roc_curve_manual,
    auc_score,
    roc_auc_score_manual,
    threshold_analysis,
)


def test_confusion_matrix_at_threshold() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.9])

    cm = confusion_matrix_at_threshold(y_true, y_scores, threshold=0.5)

    assert cm["TP"] == 1
    assert cm["TN"] == 2
    assert cm["FP"] == 0
    assert cm["FN"] == 1


def test_threshold_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.9])

    metrics = threshold_metrics(y_true, y_scores, threshold=0.5)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["fpr"] == pytest.approx(0.0)
    assert metrics["tpr"] == pytest.approx(0.5)


def test_auc_score_simple_triangle() -> None:
    x = np.array([0, 1])
    y = np.array([0, 1])

    result = auc_score(x, y)

    assert result == pytest.approx(0.5)


def test_roc_auc_score_is_between_zero_and_one() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.9])

    auc = roc_auc_score_manual(y_true, y_scores)

    assert 0 <= auc <= 1


def test_perfect_roc_auc_score() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.8, 0.9])

    auc = roc_auc_score_manual(y_true, y_scores)

    assert auc == pytest.approx(1.0)


def test_random_like_roc_auc_score() -> None:
    y_true = np.array([0, 1])
    y_scores = np.array([0.5, 0.5])

    auc = roc_auc_score_manual(y_true, y_scores)

    assert auc == pytest.approx(0.5)


def test_roc_curve_shapes_match() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.9])

    fpr, tpr, thresholds = roc_curve_manual(y_true, y_scores)

    assert fpr.shape == tpr.shape
    assert fpr.shape == thresholds.shape


def test_threshold_analysis_returns_results() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.35, 0.9])

    results = threshold_analysis(y_true, y_scores, thresholds=np.array([0.3, 0.5]))

    assert len(results) == 2
    assert "precision" in results[0]
    assert "recall" in results[0]


def test_roc_auc_raises_error_when_only_one_class_present() -> None:
    y_true = np.array([1, 1, 1])
    y_scores = np.array([0.7, 0.8, 0.9])

    with pytest.raises(ValueError, match="both classes"):
        roc_auc_score_manual(y_true, y_scores)


def test_roc_auc_raises_error_for_shape_mismatch() -> None:
    y_true = np.array([0, 1, 1])
    y_scores = np.array([0.2, 0.8])

    with pytest.raises(ValueError, match="Shape mismatch"):
        roc_auc_score_manual(y_true, y_scores)