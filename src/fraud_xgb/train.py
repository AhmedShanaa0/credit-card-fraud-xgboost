"""Train from the command line: same pipeline as the notebook.

uv run fraud-train                 # full run (10 search iterations, 3-fold CV)
uv run fraud-train --n-iter 3      # quick run
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from .config import DATA_DIR, ID_COL, ROOT, SEED, TARGET
from .features import add_features
from .modeling import build_pipeline, build_search

log = logging.getLogger("fraud_xgb")


def _py(value):
    """numpy scalar -> plain Python, so it can be written to JSON."""
    return value.item() if hasattr(value, "item") else value


def run(data_dir: Path, output_dir: Path, n_iter: int = 10, folds: int = 3, seed: int = SEED) -> dict:
    df_train = pd.read_csv(data_dir / "train.csv")
    df_test = pd.read_csv(data_dir / "test.csv")
    log.info("train %s | test %s", df_train.shape, df_test.shape)

    test_ids = df_test[ID_COL].copy()
    df_train = add_features(df_train.drop(columns=ID_COL))
    df_test = add_features(df_test.drop(columns=ID_COL))

    X = df_train.drop(columns=TARGET)
    y = df_train[TARGET].astype(int)

    opt = build_search(build_pipeline(X), n_iter=n_iter, folds=folds, seed=seed)
    log.info("Bayesian search: %d iterations x %d-fold CV ...", n_iter, folds)
    opt.fit(X, y)
    log.info("Best CV ROC-AUC: %.5f", opt.best_score_)

    best = opt.best_estimator_
    proba = best.predict_proba(df_test)[:, 1]

    for sub_dir in ("models", "reports", "submissions"):
        (output_dir / sub_dir).mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame({"id": test_ids, "is_fraud": proba})
    submission.to_csv(output_dir / "submissions" / "submission.csv", index=False)
    joblib.dump(best, output_dir / "models" / "xgb_pipeline.joblib")

    metrics = {
        "cv_roc_auc": float(opt.best_score_),
        "cv_folds": folds,
        "search_iterations": n_iter,
        "seed": seed,
        "n_train_rows": int(len(X)),
        "fraud_rate": float(y.mean()),
        "best_params": {k: _py(v) for k, v in opt.best_params_.items()},
    }
    (output_dir / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with train.csv and test.csv")
    p.add_argument("--output-dir", type=Path, default=ROOT, help="models/, reports/ and submissions/ go here")
    p.add_argument("--n-iter", type=int, default=10, help="BayesSearchCV iterations")
    p.add_argument("--folds", type=int, default=3, help="stratified CV folds")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    metrics = run(a.data_dir, a.output_dir, a.n_iter, a.folds, a.seed)
    log.info("Saved model, submission and metrics. CV ROC-AUC = %.4f", metrics["cv_roc_auc"])


if __name__ == "__main__":
    main()
