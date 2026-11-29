from __future__ import annotations

import argparse
from pathlib import Path

from .data_loader import find_first_csv, load_csv_dataset
from .knn import KNNClassifier
from .metrics import (
    accuracy_score,
    confusion_counts,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from .plotting import plot_k_sweep
from .preprocessing import fit_min_max, transform_min_max
from .split import train_test_split
from .tuning import best_k, k_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plain Python KNN classification (no ML libraries)."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to CSV dataset. If omitted, first CSV in data/ is used.",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        default=None,
        help="Name of label column. Defaults to last CSV column.",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of dataset used for test split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="Skip the k hyperparameter sweep and plot generation.",
    )
    parser.add_argument(
        "--plot-path",
        type=str,
        default="docs/k_sweep.png",
        help="Where to save the accuracy/error-vs-k plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    if args.data:
        csv_path = Path(args.data)
        if not csv_path.is_absolute():
            csv_path = project_root / csv_path
    else:
        csv_path = find_first_csv(data_dir)
        if csv_path is None:
            raise FileNotFoundError(
                "No CSV dataset found in data/. Add a Kaggle CSV file and rerun."
            )

    features, labels, feature_columns = load_csv_dataset(
        csv_path=csv_path,
        label_column=args.label_column,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features=features,
        labels=labels,
        test_size=args.test_size,
        seed=args.seed,
    )

    mins, maxs = fit_min_max(x_train)
    x_train_scaled = transform_min_max(x_train, mins, maxs)
    x_test_scaled = transform_min_max(x_test, mins, maxs)

    model = KNNClassifier(k=args.k)
    model.fit(x_train_scaled, y_train)
    y_pred = model.predict(x_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    confusion = confusion_counts(y_test, y_pred)

    print(f"Dataset: {csv_path}")
    print(f"Features: {len(feature_columns)} -> {feature_columns}")
    print(f"Train samples: {len(x_train)} | Test samples: {len(x_test)}")
    print(f"k: {args.k}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(f"MSE:       {mse:.4f}")
    print(
        f"Confusion matrix: TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']}"
    )
    print("Confusion counts (actual -> predicted -> count):")
    for actual_label, preds in confusion.items():
        print(f"  {actual_label}: {preds}")

    if not args.no_sweep:
        sweep_results = k_sweep(x_train_scaled, y_train, x_test_scaled, y_test)
        chosen_k, chosen_accuracy = best_k(sweep_results)

        plot_path = Path(args.plot_path)
        if not plot_path.is_absolute():
            plot_path = project_root / plot_path
        saved_path = plot_k_sweep(sweep_results, plot_path)

        print()
        print("K hyperparameter sweep (k, accuracy, error_rate):")
        for k_value, sweep_accuracy, sweep_error in sweep_results:
            print(f"  k={k_value:>2}: accuracy={sweep_accuracy:.4f} error={sweep_error:.4f}")
        print(f"Best k: {chosen_k} (accuracy={chosen_accuracy:.4f})")
        print(f"Saved accuracy/error-vs-k plot to: {saved_path}")


if __name__ == "__main__":
    main()

