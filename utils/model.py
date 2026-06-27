"""
Model loading and inference utilities.
Keeps all ML logic separate from the Streamlit UI.
"""

import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Resolve paths relative to the project root
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH   = BASE_DIR / "KNN_heart.pkl"
SCALER_PATH  = BASE_DIR / "scaler.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"


def load_artifacts():
    """Load and return (model, scaler, expected_columns)."""
    model           = joblib.load(MODEL_PATH)
    scaler          = joblib.load(SCALER_PATH)
    expected_columns = joblib.load(COLUMNS_PATH)
    return model, scaler, expected_columns


def preprocess(raw_input: dict, scaler, expected_columns) -> np.ndarray:
    """
    One-hot-encode categorical fields, align to expected columns,
    scale, and return a 2-D numpy array ready for prediction.
    """
    df = pd.DataFrame([raw_input])

    # Fill any missing one-hot columns with 0
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_columns]
    return scaler.transform(df)


def predict(model, scaled_input: np.ndarray) -> tuple[int, float, float]:
    """
    Return (label, prob_low_risk, prob_high_risk).
    label: 0 = low risk, 1 = high risk.
    """
    label = int(model.predict(scaled_input)[0])
    proba = model.predict_proba(scaled_input)[0]   # [P(0), P(1)]
    return label, float(proba[0]), float(proba[1])
