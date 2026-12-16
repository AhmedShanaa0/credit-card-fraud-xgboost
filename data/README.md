# Data

The dataset is **not** included in this repository.

1. Download `train.csv` and `test.csv` from the original source: **[https://www.kaggle.com/competitions/playground-series-s6e11/data]**.
2. Put both files in this folder (`data/train.csv`, `data/test.csv`).

| File | Shape | Notes |
|---|---|---|
| `train.csv` | 699,960 rows x 26 columns | includes `id` and the target `is_fraud` |
| `test.csv` | 299,984 rows x 25 columns | includes `id`, no target |

**Columns**

* Numeric: `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`,
  `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`,
  `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`
* Categorical: `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`
* Boolean flags: `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`,
  `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`
* Target: `is_fraud` (1 = fraud), about 1.67% positives
