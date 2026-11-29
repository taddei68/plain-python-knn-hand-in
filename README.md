# Plain Python KNN Classification

This project implements a K-Nearest Neighbors (KNN) classifier and evaluates it on the included Pima Indians Diabetes dataset. NumPy handles arrays and numerical calculations; the distance calculation, neighbor selection and voting do not use a machine-learning library.

## Requirements

- Python and pip. The project was run with Python 3.14; no minimum version has been established.
- NumPy and Matplotlib for running the program. The requirements file also installs pytest for running tests.

## Set up the environment

Open PowerShell in the repository root (the folder containing this README), then create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell says running scripts is disabled, allow local scripts for the current terminal session and try activation again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `source .venv/bin/activate` instead of the PowerShell activation command.

Install the dependencies:

```text
python -m pip install -r requirements.txt
```

## Run the classifier

From the repository root, with the virtual environment activated, run:

```text
python -m src.main
```

No download is needed: the repository includes `data/pima-indians-diabetes.csv`. By default, the program selects the first CSV in `data/` in alphabetical order, uses `k=5`, a 20% test split and random seed 42. It prints the metrics and confusion counts, then compares odd `k` values from 1 to 19 and saves a graph to `docs/k_sweep.png`.

## Run options

Skip the k sweep and graph:

```text
python -m src.main --no-sweep
```

Choose the dataset, label column, number of neighbors, test split and random seed:

```text
python -m src.main --data data/pima-indians-diabetes.csv --label-column Outcome --k 5 --test-size 0.2 --seed 42
```

Save the graph to another path:

```text
python -m src.main --plot-path docs/custom_name.png
```

Replace the dataset path and label column with your own when needed. A custom CSV must have a header row and numeric feature values and labels; without `--label-column`, the program uses the last column as the label. Run `python -m src.main --help` to see all options.

## Run the tests

```text
python -m pytest
```

Pytest reports a dot for each passing test and a summary such as `1 passed`. Use `python -m pytest -v` to see test names; the tests check expected values rather than printing the classifier's results.

## Report and limitations

The one-page report is in `docs/KNN_hand_in_short.pdf`. This classifier demonstrates KNN; it is not a reliable diagnostic tool. The experiment uses one train/test split, and its dataset represents a specific population.

GitHub Copilot was used for coding assistance. The author reviewed, adapted and tested its suggestions.
