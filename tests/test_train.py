import json

import joblib
import pandas as pd
from synthetic import make_frame

from fraud_xgb.features import add_features
from fraud_xgb.train import main


def test_end_to_end_on_tiny_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    make_frame(1500, 0, True, seed=0).to_csv(data / "train.csv", index=False)
    make_frame(400, 1500, False, seed=1).to_csv(data / "test.csv", index=False)

    main(["--data-dir", str(data), "--output-dir", str(tmp_path), "--n-iter", "2", "--folds", "2"])

    sub = pd.read_csv(tmp_path / "submissions" / "submission.csv")
    assert list(sub.columns) == ["id", "is_fraud"] and len(sub) == 400
    assert sub["is_fraud"].between(0, 1).all()

    metrics = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert 0.5 < metrics["cv_roc_auc"] <= 1.0
    assert (tmp_path / "models" / "xgb_pipeline.joblib").exists()

    model = joblib.load(tmp_path / "models" / "xgb_pipeline.joblib")  # the saved pipeline reloads
    new_rows = add_features(make_frame(10, 0, False, seed=3).drop(columns="id"))
    assert model.predict_proba(new_rows).shape == (10, 2)
