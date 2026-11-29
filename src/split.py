from __future__ import annotations

import numpy as np


def train_test_split(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split features and labels into train and test partitions.

    Mirrors the lecture's shuffle-then-slice approach (numpy.random shuffle
    of row indices, then split by ratio) instead of a boolean membership test.
    """
    if len(features) != len(labels):
        raise ValueError("Features and labels must have the same length.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    indices = np.arange(len(features))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    test_count = max(1, int(len(indices) * test_size))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    x_train = features[train_idx]
    x_test = features[test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]

    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError("Split produced an empty train or test set. Adjust test_size.")

    return x_train, x_test, y_train, y_test

