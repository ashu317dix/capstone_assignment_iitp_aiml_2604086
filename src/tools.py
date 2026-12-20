import os
import re
from functools import lru_cache

import pandas as pd

ORDERS_CLEAN = os.path.join("data", "processed", "orders_clean.csv")
ORDERS_MODEL = os.path.join("data", "processed", "orders_model.csv")
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
POLICY_DELAY = "P01"


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(ORDERS_CLEAN).set_index("order_id", drop=False)


@lru_cache(maxsize=1)
def _model_table():
    return pd.read_csv(ORDERS_MODEL)


def _check_id(order_id):
    """Return (clean_id, None) or (None, error_dict)."""
    oid = str(order_id).strip().upper() if order_id is not None else ""
    if not ORDER_ID_PATTERN.match(oid):
        return None, {"error": f"Malformed order ID '{order_id}'. Expected ORD followed by exactly 6 digits."}
    if oid not in _orders().index:
        return None, {"error": f"Order {oid} was not found."}
    return oid, None


def get_order_details(order_id):
    """Read one order from data/processed/orders_clean.csv."""
    oid, err = _check_id(order_id)
    if err:
        return err
    row = _orders().loc[oid]
    promised, actual = int(row["promised_eta_min"]), int(row["actual_delivery_min"])
    return {"order_id": oid, "payment_mode": row.get("payment_mode"), "promised_eta_min": promised,
            "actual_delivery_min": actual, "delay_min": actual - promised,
            "order_value_inr": float(row["order_value_inr"]), "membership_level": row.get("membership_level")}


def compensation_for_delay(delay_min):
    """Policy P01: 60+ minutes late gives INR 100, 30+ gives INR 50, otherwise nothing."""
    if delay_min >= 60:
        return 100
    if delay_min >= 30:
        return 50
    return 0


def check_delay_compensation(order_id):
    """Apply policy P01 to the order's delay."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    return {"order_id": details["order_id"], "delay_min": delay,
            "compensation_inr": compensation_for_delay(delay), "policy_id": POLICY_DELAY}


def predict_refund_risk(order_id):
    """Score the order with the Part B champion (models/model_v2.pkl) at RISK_THRESHOLD."""
    from src.predict import RISK_THRESHOLD, load_model
    from src.train import model_inputs
    oid, err = _check_id(order_id)
    if err:
        return err
    table = _model_table()
    row = table[table["order_id"] == oid]
    bundle = load_model("v2")
    X = model_inputs(row).reindex(columns=bundle["features"], fill_value=0.0)
    p = float(bundle["model"].predict_proba(X)[:, 1][0])
    return {"order_id": oid, "risk_probability": round(p, 4), "threshold": RISK_THRESHOLD,
            "at_or_above_threshold": bool(p >= RISK_THRESHOLD), "model_version": "v2"}


def search_policy(query):
    """Top 3 policy chunks for the query with their cosine scores."""
    from src.rag import retrieve
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": h["policy_id"], "score": round(h["score"], 4),
                                         "text": h["text"]} for h in hits]}


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}