from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, safe for headless/CI runs
import matplotlib.pyplot as plt


def plot_k_sweep(
    results: list[tuple[int, float, float]],
    output_path: Path,
) -> Path:
    """Plot accuracy and error rate vs k, saving the figure as a PNG.

    KNN has no training loss curve (it is not trained iteratively), so this
    plot serves as the "accuracy/loss" graph required by the assignment:
    accuracy vs k on one axis, error rate (1 - accuracy) vs k on the other.
    """
    k_values = [row[0] for row in results]
    accuracies = [row[1] for row in results]
    error_rates = [row[2] for row in results]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, accuracies, marker="o", label="Accuracy")
    ax.plot(k_values, error_rates, marker="s", label="Error rate (1 - accuracy)")
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("Score")
    ax.set_title("KNN performance vs k")
    ax.set_xticks(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path
