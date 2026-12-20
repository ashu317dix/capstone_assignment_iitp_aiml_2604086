"""Part F: real-time and batch refund-risk scoring with the Part B champion.

predict_one(order_dict)              -> risk probability for one cleaned order
predict_batch(input_csv, output_csv) -> scores a whole file of cleaned orders
"""
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.predict import RISK_THRESHOLD, load_model
from src.train import TARGET, model_inputs

MODEL_VERSION = "v2"
SEGMENTER = os.path.join("models", "segmenter.pkl")
SEGMENT_MAP = os.path.join("data", "processed", "customer_segments.csv")


@lru_cache(maxsize=4)
def _bundle(version):
    return load_model(version)


@lru_cache(maxsize=1)
def _segmenter():
    return joblib.load(SEGMENTER)


@lru_cache(maxsize=1)
def _known_segments():
    seg = pd.read_csv(SEGMENT_MAP)
    return dict(zip(seg["customer_id"], seg["segment"]))


def add_segment(feats):
    """Known customers keep their Part B segment; new customers are placed by the saved K-means."""
    seg = feats["customer_id"].map(_known_segments())
    new = seg.isna()
    if new.any():
        s = _segmenter()
        X = s["scaler"].transform(feats.loc[new, s["columns"]])
        seg[new] = pd.Series(s["kmeans"].predict(X), index=feats.index[new]).map(s["names"])
    return feats.assign(segment=seg)


def _score(clean_df, version):
    bundle = _bundle(version)
    feats = add_segment(build_features(clean_df))
    if TARGET not in feats:
        feats[TARGET] = 0  # model_inputs drops it; it is never used for scoring
    X = model_inputs(feats).reindex(columns=bundle["features"], fill_value=0.0)
    return bundle["model"].predict_proba(X)[:, 1]


def predict_one(order_dict, version=MODEL_VERSION):
    """Refund-risk probability (float) for one cleaned order given as a dict."""
    return float(_score(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version=MODEL_VERSION, threshold=None):
    """Score every order in input_csv, write order_id, risk_probability and flag to output_csv."""
    threshold = RISK_THRESHOLD if threshold is None else threshold
    df = pd.read_csv(input_csv)
    probs = _score(df, version)
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": probs, "flag": probs >= threshold})
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out.to_csv(output_csv, index=False, float_format="%.12f")
    return np.asarray(probs)