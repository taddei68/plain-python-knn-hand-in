from __future__ import annotations

import numpy as np


def fit_min_max(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature min and max values from training data.

    Scaling is not shown in the lecture's reference code, but it is kept here
    deliberately: without it, features with large raw ranges (e.g. Insulin,
    Glucose) dominate Euclidean distance and drown out features with small
    ranges (e.g. DiabetesPedigreeFunction), which distorts KNN's neighbor
    selection.
    """
    if data.size == 0:
        raise ValueError("Training data is empty.")

    mins = data.min(axis=0)
    maxs = data.max(axis=0)
    return mins, maxs


def transform_min_max(
    data: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
) -> np.ndarray:
    """Apply min-max scaling to data using provided min and max vectors."""
    ranges = maxs - mins
    safe_ranges = np.where(ranges == 0, 1.0, ranges)
    scaled = (data - mins) / safe_ranges
    scaled = np.where(ranges == 0, 0.0, scaled)
    return scaled

