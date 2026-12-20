RISK_THRESHOLD = 0.2
import os
import joblib

MODEL_DIR = "models"


def load_model(version="v2"):
    """Load a saved model bundle: a dict with 'model', 'features', 'name' (and 'threshold' for v2)."""
    return joblib.load(os.path.join(MODEL_DIR, f"model_{version}.pkl"))