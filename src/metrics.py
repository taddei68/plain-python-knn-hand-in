from __future__ import annotations

from collections import defaultdict

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute accuracy on empty data.")

    correct = int(np.sum(y_true == y_pred))
    return correct / len(y_true)


def confusion_counts(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict[str, int]]:
    """Return confusion counts as nested dict: actual -> predicted -> count.

    General-purpose (works for any number of classes), used for display.
    """
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for actual, predicted in zip(y_true, y_pred):
        matrix[str(actual)][str(predicted)] += 1

    return {k: dict(v) for k, v in matrix.items()}


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, positive_label: float = 1.0
) -> dict[str, int]:
    """Return binary confusion matrix counts: tp, tn, fp, fn.

    Vectorized with numpy boolean masks, equivalent to the lecture's manual
    loop over (y == 1/0, pred == 1/0).
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    actual_positive = y_true == positive_label
    actual_negative = ~actual_positive
    pred_positive = y_pred == positive_label
    pred_negative = ~pred_positive

    tp = int(np.sum(actual_positive & pred_positive))
    tn = int(np.sum(actual_negative & pred_negative))
    fp = int(np.sum(actual_negative & pred_positive))
    fn = int(np.sum(actual_positive & pred_negative))

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def precision_score(
    y_true: np.ndarray, y_pred: np.ndarray, positive_label: float = 1.0
) -> float:
    """Precision = TP / (TP + FP)."""
    cm = confusion_matrix(y_true, y_pred, positive_label)
    denominator = cm["tp"] + cm["fp"]
    return cm["tp"] / denominator if denominator else 0.0


def recall_score(
    y_true: np.ndarray, y_pred: np.ndarray, positive_label: float = 1.0
) -> float:
    """Recall = TP / (TP + FN)."""
    cm = confusion_matrix(y_true, y_pred, positive_label)
    denominator = cm["tp"] + cm["fn"]
    return cm["tp"] / denominator if denominator else 0.0


def f1_score(
    y_true: np.ndarray, y_pred: np.ndarray, positive_label: float = 1.0
) -> float:
    """F1 = 2*TP / (2*TP + FP + FN), the harmonic mean of precision and recall."""
    cm = confusion_matrix(y_true, y_pred, positive_label)
    denominator = 2 * cm["tp"] + cm["fp"] + cm["fn"]
    return (2 * cm["tp"]) / denominator if denominator else 0.0


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error between true and predicted labels."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute MSE on empty data.")

    return float(np.mean((y_true - y_pred) ** 2))

