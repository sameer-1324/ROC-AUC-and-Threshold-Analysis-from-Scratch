from __future__ import annotations

import numpy as np


def _validate_binary_classification_scores(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate binary classification labels and prediction scores.

    y_true must contain only 0 and 1.
    y_scores can be probabilities or raw model scores.
    """

    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    if y_true.size == 0:
        raise ValueError("y_true cannot be empty.")

    if y_scores.size == 0:
        raise ValueError("y_scores cannot be empty.")

    if y_true.shape != y_scores.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_true.shape}, "
            f"but y_scores has shape {y_scores.shape}."
        )

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only binary labels: 0 and 1.")

    unique_labels = np.unique(y_true)

    if unique_labels.size != 2:
        raise ValueError("y_true must contain both classes: 0 and 1.")

    return y_true, y_scores


def confusion_matrix_at_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, int]:
    """
    Compute TP, TN, FP, FN at a specific threshold.

    If score >= threshold, prediction is 1.
    Otherwise, prediction is 0.
    """

    y_true, y_scores = _validate_binary_classification_scores(y_true, y_scores)

    y_pred = (y_scores >= threshold).astype(int)

    true_positive = np.sum((y_true == 1) & (y_pred == 1))
    true_negative = np.sum((y_true == 0) & (y_pred == 0))
    false_positive = np.sum((y_true == 0) & (y_pred == 1))
    false_negative = np.sum((y_true == 1) & (y_pred == 0))

    return {
        "TP": int(true_positive),
        "TN": int(true_negative),
        "FP": int(false_positive),
        "FN": int(false_negative),
    }


def threshold_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute accuracy, precision, recall, F1, TPR, and FPR
    at a specific threshold.
    """

    cm = confusion_matrix_at_threshold(y_true, y_scores, threshold)

    tp = cm["TP"]
    tn = cm["TN"]
    fp = cm["FP"]
    fn = cm["FN"]

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total

    precision_denominator = tp + fp
    recall_denominator = tp + fn
    fpr_denominator = fp + tn

    precision = tp / precision_denominator if precision_denominator != 0 else 0.0
    recall = tp / recall_denominator if recall_denominator != 0 else 0.0
    fpr = fp / fpr_denominator if fpr_denominator != 0 else 0.0

    f1_denominator = precision + recall
    f1 = 2 * precision * recall / f1_denominator if f1_denominator != 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tpr": float(recall),
        "fpr": float(fpr),
    }


def roc_curve_manual(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC curve values manually.

    Returns
    -------
    tuple
        fpr_values, tpr_values, thresholds
    """

    y_true, y_scores = _validate_binary_classification_scores(y_true, y_scores)

    unique_scores = np.unique(y_scores)

    thresholds = np.r_[np.inf, unique_scores[::-1], -np.inf]

    fpr_values = []
    tpr_values = []

    for threshold in thresholds:
        metrics = threshold_metrics(y_true, y_scores, threshold)

        fpr_values.append(metrics["fpr"])
        tpr_values.append(metrics["tpr"])

    return (
        np.array(fpr_values, dtype=float),
        np.array(tpr_values, dtype=float),
        thresholds,
    )


def auc_score(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Compute area under a curve using the trapezoidal rule.

    For ROC-AUC:
    x = FPR values
    y = TPR values
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError(
            f"Shape mismatch: x has shape {x.shape}, but y has shape {y.shape}."
        )

    sorted_indices = np.argsort(x)

    x_sorted = x[sorted_indices]
    y_sorted = y[sorted_indices]

    widths = x_sorted[1:] - x_sorted[:-1]
    heights = (y_sorted[1:] + y_sorted[:-1]) / 2

    area = np.sum(widths * heights)

    return float(area)


def roc_auc_score_manual(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """
    Compute ROC-AUC score manually.
    """

    fpr, tpr, _ = roc_curve_manual(y_true, y_scores)

    return auc_score(fpr, tpr)


def threshold_analysis(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """
    Compute metrics across many thresholds.

    Useful for choosing a threshold based on business needs.
    """

    y_true, y_scores = _validate_binary_classification_scores(y_true, y_scores)

    if thresholds is None:
        thresholds = np.linspace(0, 1, 101)

    results = []

    for threshold in thresholds:
        metrics = threshold_metrics(y_true, y_scores, float(threshold))
        results.append(metrics)

    return results