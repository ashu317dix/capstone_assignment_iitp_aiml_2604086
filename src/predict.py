RISK_THRESHOLD = 0.2
import os
import joblib

MODEL_DIR = "models"


def load_model(version="v2"):
    """Load a saved model bundle: a dict with 'model', 'features', 'name' (and 'threshold' for v2)."""
    return joblib.load(os.path.join(MODEL_DIR, f"model_{version}.pkl"))


def predict_one(order_dict, version="v2"):
    from src.serve import predict_one as score_one
    return score_one(order_dict, version=version)


def predict_batch(input_csv, output_csv, version="v2", threshold=None):
    from src.serve import predict_batch as score_batch
    return score_batch(input_csv, output_csv, version=version, threshold=threshold)
