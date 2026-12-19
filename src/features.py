import numpy as np
import pandas as pd

NOMINAL = ["city_tier", "cuisine_category", "payment_mode", "weather"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}   # by rank, not alphabet
BAND_EDGES = [0, 2, 5, 8, np.inf]                          # km
BAND_LABELS = ["short", "local", "medium", "long"]


def build_features(df):
    """Add model features to cleaned orders. Never uses refund_requested."""
    out = df.copy()

    dates = pd.to_datetime(out["order_date"])
    out["order_month"] = dates.dt.month
    out["order_dayofweek"] = dates.dt.dayofweek               # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    assert (out["promised_eta_min"] > 0).all(), "promised ETA must be above 0"
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]   # negative = early
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]

    assert (out["items_count"] > 0).all(), "items_count must be above 0"
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    band = pd.cut(out["delivery_distance_km"], bins=BAND_EDGES,
                  labels=BAND_LABELS, right=False)        # [0,2) [2,5) [5,8) [8,inf)
    assert band.notna().all(), "every order must get a distance band"
    out["distance_band"] = band.astype(str)

    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)
    assert out["membership_level_code"].notna().all(), "unknown membership level"

    dummies = pd.get_dummies(out[NOMINAL], dtype=int)    # one 0/1 column per category
    return pd.concat([out, dummies], axis=1)