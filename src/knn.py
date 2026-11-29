from __future__ import annotations

from collections import Counter

import numpy as np


class KNNClassifier:
    """A plain Python/numpy KNN classifier using Euclidean distance.

    The distance calculation, neighbor sorting and majority vote are all
    implemented manually (no scikit-learn or similar ML library). numpy is
    used only as an array/math backend, mirroring the lecture's reference
    implementation (numpy.linalg.norm for distance).
    """

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be at least 1.")
        self.k = k
        self._train_features: np.ndarray | None = None
        self._train_labels: np.ndarray | None = None

    @staticmethod
    def _euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            raise ValueError("Feature vectors must have the same length.")

        return float(np.linalg.norm(a - b))

    def fit(self, features: np.ndarray, labels: np.ndarray) -> None:
        if len(features) != len(labels):
            raise ValueError("Features and labels must have the same length.")
        if len(features) == 0:
            raise ValueError("Training data is empty.")

        self._train_features = features
        self._train_labels = labels

    def predict_one(self, sample: np.ndarray) -> float:
        if self._train_features is None:
            raise RuntimeError("Model must be fitted before prediction.")

        # Vectorized distance from `sample` to every training point, then
        # sort by distance (ascending) and take the k nearest.
        distances = np.linalg.norm(self._train_features - sample, axis=1)
        nearest_order = np.argsort(distances)[: self.k]
        nearest_labels = self._train_labels[nearest_order]

        vote_counts = Counter(int(label) for label in nearest_labels)
        return float(vote_counts.most_common(1)[0][0])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.array([self.predict_one(sample) for sample in features])

