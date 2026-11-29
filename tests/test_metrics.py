import numpy as np

from src.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)


def test_metrics_hand_verified_case():
    """
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 1, 1]

    Hand-verified expected results:
      TP=2 (idx 0,4), TN=1 (idx 2), FP=1 (idx 3), FN=1 (idx 1)
      Accuracy  = 3/5 = 0.6
      Precision = 2/3
      Recall    = 2/3
      F1        = 2/3
      MSE       = 2/5 = 0.4
    """
    y_true = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
    y_pred = np.array([1.0, 0.0, 0.0, 1.0, 1.0])

    cm = confusion_matrix(y_true, y_pred)
    assert cm == {"tp": 2, "tn": 1, "fp": 1, "fn": 1}

    assert accuracy_score(y_true, y_pred) == 0.6
    assert precision_score(y_true, y_pred) == 2 / 3
    assert recall_score(y_true, y_pred) == 2 / 3
    assert f1_score(y_true, y_pred) == 2 / 3
    assert mean_squared_error(y_true, y_pred) == 0.4
