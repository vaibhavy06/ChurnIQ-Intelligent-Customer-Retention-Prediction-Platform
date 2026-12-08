"""Per-customer SHAP explanations in business-readable form."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.predict import load_model, predict_proba
from src.models.validation import risk_level
from src.utils.logging import get_logger

logger = get_logger(__name__)


def explain_customer(customer_row: pd.Series | dict,
                     model_payload: dict | None = None) -> dict[str, Any]:
    """Generate a human-readable explanation for a single customer.

    ``customer_row`` may be a Series or dict of raw Telco features.
    Returns probability, risk level, top SHAP contributions and model
    version. SHAP contributions are associations, not causal claims.
    """
    import shap

    payload = model_payload or load_model()
    model = payload["model"]

    row = pd.DataFrame([customer_row])
    prob = float(predict_proba(payload, row)[0])
    threshold = payload.get("threshold", 0.5)

    # SHAP in engineered-feature space
    engineered = row.copy()
    from src.features.engineering import engineer_features
    engineered = engineer_features(engineered)
    feature_names = list(engineered.columns)

    def f(df: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(df)[:, 1]

    contributions: list[dict[str, Any]] = []
    try:
        explainer = shap.Explainer(f, engineered)
        sv = explainer(engineered)
        arr = np.asarray(sv.values)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        vals = arr.ravel()
        base = float(np.asarray(sv.base_values).ravel()[0])
    except Exception:
        # Tree fallback on transformed features
        try:
            inner = model
            pre = None
            while hasattr(inner, "named_steps"):
                pre = inner.named_steps.get("preprocess", pre)
                inner = inner.named_steps.get("model", inner)
            X_t = pre.transform(engineered) if pre is not None else engineered
            explainer = shap.TreeExplainer(inner)
            raw = explainer.shap_values(X_t)
            if isinstance(raw, list):
                raw = raw[1]
            vals = np.asarray(raw).ravel()
            base = float(np.asarray(explainer.expected_value).ravel()[0])
        except Exception as exc:
            logger.warning("SHAP unavailable for customer explanation: %s", exc)
            vals = np.zeros(len(feature_names))
            base = prob

    order = np.argsort(-np.abs(vals))[:10]
    for i in order:
        contributions.append({
            "feature": feature_names[i] if i < len(feature_names) else f"f{i}",
            "shap_value": float(vals[i]),
            "direction": "increases churn risk" if vals[i] > 0
                         else "decreases churn risk",
        })

    return {
        "customer_id": customer_row.get("customerID", "UNKNOWN"),
        "churn_probability": round(prob, 4),
        "churn_predicted": bool(prob >= threshold),
        "risk_level": risk_level(prob),
        "decision_threshold": threshold,
        "base_value": base,
        "top_risk_factors": [c["feature"] for c in contributions
                             if c["shap_value"] > 0][:5],
        "top_protective_factors": [c["feature"] for c in contributions
                                   if c["shap_value"] < 0][:5],
        "contributions": contributions,
        "model_version": payload.get("version", "unknown"),
        "disclaimer": ("SHAP values describe feature associations with the "
                       "model's prediction, not causal effects."),
    }
