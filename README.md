# Plain Python KNN Classification

This project implements a K-Nearest Neighbors (KNN) classifier and evaluates it on the included Pima Indians Diabetes dataset. NumPy handles arrays and numerical calculations; the distance calculation, neighbor selection and voting do not use a machine-learning library.

## Requirements

- Python and pip. The project was run with Python 3.14; no minimum version has been established.
- NumPy and Matplotlib for running the program. The requirements file also installs pytest for running tests.

## Install and run

Open a terminal in the repository root, then create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with `source .venv/bin/activate` instead.

Install the dependencies and run the classifier:

```text
python -m pip install -r requirements.txt
python -m src.main
```

The included CSV is used automatically. The default run uses `k=5`, a 20% test split and random seed 42. It prints the metrics and confusion counts, then compares odd `k` values from 1 to 19 and saves the graph to `docs/k_sweep.png`.

To skip the sweep, run `python -m src.main --no-sweep`. Run `python -m src.main --help` for the other options, including a different CSV path or label column. A custom CSV needs a header row and numeric feature values and labels; by default the last column is the label.

## Run the tests

```text
python -m pytest
```

## Report and limitations

The one-page report is in `docs/KNN_hand_in_short.pdf`. This classifier demonstrates KNN; it is not a reliable diagnostic tool. The experiment uses one train/test split, and its dataset represents a specific population.

GitHub Copilot was used for coding assistance. The author reviewed, adapted and tested its suggestions.
