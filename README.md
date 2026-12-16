# Credit Card Fraud Detection with XGBoost

[![CI](https://github.com/AhmedShanaa0/credit-card-fraud-xgboost/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedShanaa0/credit-card-fraud-xgboost/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Predicting fraudulent card transactions on a highly imbalanced dataset (about 1.7% fraud, ~700k training rows)
using an **XGBoost** classifier in a scikit-learn `Pipeline`, tuned with Bayesian optimization and evaluated by **ROC-AUC**.

> **Dataset:** [Predicting Credit Card Fraud (Kaggle)](https://www.kaggle.com/competitions/playground-series-s6e11/data). The data is not stored in this repo, see [`data/README.md`](data/README.md).

## Result

| Metric | Value |
|---|---|
| 3-fold stratified CV ROC-AUC (best of 10 search iterations) | **0.9452** |

Best hyperparameters and run details are in [`reports/metrics.json`](reports/metrics.json).

## Approach

1. **Data inspection:** shapes, types, summary statistics, missing values (none) and duplicates (none).
2. **Feature engineering:** ratios (`amt_to_balance`, `amt_per_txn`, `dist_per_hour`), cyclic hour of day
   (`hour_sin`, `hour_cos`), `risk_flags` (count of raised boolean flags) and `cvv_velocity`.
3. **Preprocessing** (inside the pipeline, so it is fit on training folds only): `TargetEncoder` for the 5 categorical
   columns, boolean columns cast to int, numeric columns passed through.
4. **Model:** `XGBClassifier` with `eval_metric="auc"`.
5. **Tuning:** `BayesSearchCV`, 3-fold `StratifiedKFold`, scoring `roc_auc`, 10 iterations.
6. **Prediction:** fraud probabilities for the test set, saved as `submissions/submission.csv`.

## Project structure

```
.
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # step-by-step walkthrough with the results of the original run
├── src/fraud_xgb/                  # the same pipeline as an installable package
│   ├── config.py                   #   paths and constants
│   ├── features.py                 #   feature engineering
│   ├── modeling.py                 #   pipeline + hyperparameter search
│   └── train.py                    #   command line entry point (fraud-train)
├── tests/                          # pytest, runs on tiny synthetic data
├── data/                           # put train.csv and test.csv here (git-ignored)
├── models/                         # fitted pipeline (git-ignored)
├── reports/                        # metrics.json
├── submissions/                    # generated submission.csv (git-ignored)
├── .github/                        # CI workflow + Dependabot
├── pyproject.toml                  # dependencies, tool config, `fraud-train` command
├── uv.lock                         # exact versions, for reproducible installs
└── .pre-commit-config.yaml
```

The notebook is self-contained and shows the analysis and outputs. `src/` holds the same code as a package so the
whole pipeline can be rerun with one command.

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) (install: `winget install --id=astral-sh.uv -e` on Windows,
`brew install uv` on macOS).

```bash
git clone https://github.com/AhmedShanaa0/credit-card-fraud-xgboost.git
cd credit-card-fraud-xgboost

uv sync --extra notebooks        # creates .venv with the exact locked versions

# put data/train.csv and data/test.csv in place (see data/README.md), then either:
uv run jupyter lab               # open notebooks/01_eda_and_modeling.ipynb
uv run fraud-train               # full run: saves model, submission and reports/metrics.json
uv run fraud-train --n-iter 3    # quick run
```

Without uv: `pip install -e ".[notebooks]"` also works (the `scikit-learn<1.10` pin in `pyproject.toml` matters,
see below).

## Development

```bash
uv sync                          # includes the dev tools (pytest, ruff, pre-commit)
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run pre-commit install        # optional: lint and format on every commit
```

CI runs the same checks on every push and pull request.

## Notes

* `scikit-optimize` is no longer maintained and breaks with `scikit-learn` 1.10, so `scikit-learn` is pinned below 1.10.
* The fitted pipeline is saved with joblib, so the bool-to-int step in `src/` is a named function instead of the
  notebook's `lambda` (lambdas cannot be pickled). The behavior is identical.

## Ideas for improvement

* Larger or smarter hyperparameter search (more iterations, Optuna) with early stopping.
* Report PR-AUC next to ROC-AUC, since fraud is rare.
* Compare with LightGBM and CatBoost, and blend the models.
* Test additional interaction features one at a time and keep only those that help.

## License

MIT, see [LICENSE](LICENSE).
