"""Tiny synthetic frames with the real schema (tests only; metrics on it mean nothing)."""

import numpy as np
import pandas as pd

BOOLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
CATS = {
    "merchant_category": ["Groceries", "Online Retail", "Utilities", "Crypto Exchange"],
    "card_type": ["Mastercard", "Visa", "Amex"],
    "auth_method": ["OTP", "PIN", "3D Secure"],
    "channel": ["POS", "In-App", "Online"],
    "device_type": ["iPhone", "Android Phone", "Windows PC"],
}


def make_frame(n, start_id=0, with_target=True, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "id": np.arange(start_id, start_id + n),
            "amount_usd": np.round(rng.lognormal(3.3, 0.9, n), 2).clip(1),
            "hours_since_last_txn": np.round(rng.gamma(2, 3, n), 2).clip(0.01),
            "txn_count_last_24h": rng.poisson(3, n),
            "distance_from_home_km": np.round(rng.gamma(2, 7, n), 2),
            "card_age_months": rng.integers(25, 70, n),
            "customer_age": rng.integers(18, 82, n),
            "account_balance_usd": np.round(rng.lognormal(7, 1, n), 2),
            "cvv_retry_count": rng.poisson(0.09, n),
            "velocity_score": np.round(rng.gamma(3, 6, n), 1),
            "time_of_day_hour": rng.integers(0, 24, n),
            "day_of_week": rng.integers(0, 7, n),
            "merchant_risk_score": np.round(rng.random(n), 2),
            "prior_disputes": rng.poisson(0.2, n),
        }
    )
    for col, values in CATS.items():
        d[col] = rng.choice(values, n)
    for col in BOOLS:
        d[col] = rng.random(n) < 0.1
    if with_target:
        z = -3 + 0.05 * d.velocity_score + 1.5 * d.ip_country_mismatch + 2 * d.is_ai_generated_scam_attempt
        d["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return d
