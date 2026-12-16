import numpy as np
from synthetic import make_frame

from fraud_xgb.features import add_features

NEW_COLS = [
    "amt_to_balance",
    "amt_per_txn",
    "dist_per_hour",
    "hour_sin",
    "hour_cos",
    "risk_flags",
    "cvv_velocity",
]


def test_adds_expected_columns_and_keeps_input_untouched():
    df = make_frame(200).drop(columns="id")
    before = df.copy()
    out = add_features(df)
    assert all(c in out.columns for c in NEW_COLS)
    assert df.equals(before)  # add_features works on a copy


def test_values_are_sensible():
    out = add_features(make_frame(200).drop(columns="id"))
    assert np.isfinite(out[NEW_COLS].to_numpy()).all()
    assert out["risk_flags"].between(0, 6).all()
    assert out["hour_sin"].between(-1, 1).all()
