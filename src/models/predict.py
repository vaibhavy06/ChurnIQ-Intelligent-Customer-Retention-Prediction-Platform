"""Prediction helpers used by the API and dashboard.

Loads a trained artifact (Pipeline + metadata) and returns calibrated
churn probabilities with the validation-selected threshold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.engineering import engineer_features
from src.models.validation import risk_level
from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

logger = get_logger(__name__)

MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"


def list_artifacts() -> list[dict[str, Any]]:
    manifest_path = MODELS_DIR / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))["models"]
    return {}


def load_model(name: str | None = None) -> dict[str, Any]:
    """Load the latest (or named) trained model artifact."""
    artifacts = list_artifacts()
    if not artifacts:
        # Fall back to scanning the models dir.
        files = sorted(MODELS_DIR.glob("*__*.joblib"))
        if not files:
            raise FileNotFoundError(
                "No trained model artifacts found. Run `python -m src.models.train` first.")
        path = files[-1]
    elif name and name in artifacts:
        path = Path(artifacts[name])
    else:
        # Prefer xgboost, then lightgbm, then any.
        for preferred in ("xgboost", "lightgbm", "random_forest",
                          "catboost", "logistic_regression"):
            if preferred in artifacts:
                path = Path(artifacts[preferred])
                break
        else:
            path = Path(next(iter(artifacts.values())))

    payload = joblib.load(path)
    payload["artifact_path"] = str(path)
    return payload


def predict_proba(model_payload: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Return churn probabilities (P(churn)=1) for raw customer rows."""
    X = engineer_features(df)
    model = model_payload["model"]
    proba = model.predict_proba(X)
    # Column order: classes_ -> find index of class 1
    classes = list(model.classes_) if hasattr(model, "classes_") else [0, 1]
    if 1 in classes:
        idx = classes.index(1)
    else:
        idx = 1
    return proba[:, idx]


def predict(df: pd.DataFrame, model_payload: dict[str, Any] | None = None,
            customer_ids: list[str] | None = None) -> pd.DataFrame:
    """Return a predictions dataframe with probabilities and risk levels."""
    payload = model_payload or load_model()
    probs = predict_proba(payload, df)
    threshold = payload.get("threshold", 0.5)
    out = df.copy()
    if customer_ids is None and "customerID" in out.columns:
        customer_ids = out["customerID"].tolist()
    out["customer_id"] = customer_ids if customer_ids else [
        f"ROW_{i}" for i in range(len(out))]
    out["churn_probability"] = np.round(probs, 4)
    out["churn_predicted"] = (probs >= threshold).astype(int)
    out["risk_level"] = [risk_level(float(p)) for p in probs]
    out["model_version"] = payload.get("version", "unknown")
    out["decision_threshold"] = threshold
    return out
