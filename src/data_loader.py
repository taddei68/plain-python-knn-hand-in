from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np


def find_first_csv(data_dir: Path) -> Optional[Path]:
    """Return the first CSV file found in the given directory."""
    csv_files = sorted(data_dir.glob("*.csv"))
    return csv_files[0] if csv_files else None


def load_csv_dataset(
    csv_path: Path,
    label_column: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load a CSV dataset where features are numeric and labels are numeric (0/1).

    The CSV must have a header row. If label_column is not provided, the last
    column is used as the label. Returns (X, y, feature_columns) where X is a
    2D numpy array of features and y is a 1D numpy array of labels.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError("CSV file is missing a header row.")

    if label_column is None:
        label_column = headers[-1]

    if label_column not in headers:
        raise ValueError(
            f"Label column '{label_column}' not found. Available columns: {headers}"
        )

    label_index = headers.index(label_column)
    feature_columns = [name for i, name in enumerate(headers) if i != label_index]
    if not feature_columns:
        raise ValueError("No feature columns found after removing label column.")

    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    y = data[:, label_index]
    features = np.delete(data, label_index, axis=1)

    return features, y, feature_columns

