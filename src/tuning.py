from __future__ import annotations

import numpy as np

from .knn import KNNClassifier
from .metrics import accuracy_score


def k_sweep(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    k_values: list[int] | None = None,
) -> list[tuple[int, float, float]]:
    """Train and evaluate a KNN model for each value of k.

    Returns a list of (k, accuracy, error_rate) tuples, where
    error_rate = 1 - accuracy. Used to study how k affects performance and
    to plot an accuracy/error-vs-k graph.
    """
    if k_values is None:
        k_values = list(range(1, 21, 2))  # 1, 3, 5, ..., 19 (odd, avoids ties)

    results: list[tuple[int, float, float]] = []
    for k in k_values:
        model = KNNClassifier(k=k)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        accuracy = accuracy_score(y_test, y_pred)
        error_rate = 1.0 - accuracy
        results.append((k, accuracy, error_rate))

    return results


def best_k(results: list[tuple[int, float, float]]) -> tuple[int, float]:
    """Return the (k, accuracy) pair with the highest accuracy.

    Ties are broken by preferring the smallest k (simpler model).
    """
    if not results:
        raise ValueError("No sweep results to evaluate.")

    best = max(results, key=lambda item: (item[1], -item[0]))
    return best[0], best[1]
