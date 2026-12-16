"""Feature engineering (extracted unchanged from the notebook)."""

import numpy as np


def add_features(d):
    d = d.copy()

    d["amt_to_balance"] = d["amount_usd"] / (d["account_balance_usd"] + 1)
    d["amt_per_txn"] = d["amount_usd"] / (d["txn_count_last_24h"] + 1)
    d["dist_per_hour"] = d["distance_from_home_km"] / (d["hours_since_last_txn"] + 1)

    d["hour_sin"] = np.sin(2 * np.pi * d["time_of_day_hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["time_of_day_hour"] / 24)

    flags = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    d["risk_flags"] = d[flags].astype(int).sum(axis=1)
    d["cvv_velocity"] = d["cvv_retry_count"] * d["velocity_score"]

    return d
