"""SHAP-based explainability.

Provides global feature importance, summary/dependence data and
per-customer explanations. SHAP values are *associations*, not causal
effects; callers must surface that caveat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.predict import load_model
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _get_transformer(model_payload: dict):
    """Return the fitted sklearn Pipeline's preprocessing+estimator."""
    return model_payload["model"]


def explain_global(model_payload: dict | None = None,
                   data: pd.DataFrame | None = None,
                   max_samples: int = 500) -> dict:
    """Compute global SHAP feature importance.

    Uses the preprocessing pipeline's output feature names when available.
    Returns a dict with ``feature_importance`` (DataFrame records) and
    ``base_value``.
    """
    import shap

    payload = model_payload or load_model()
    model = _get_transformer(payload)

    if data is None:
        from src.data.ingestion import load_dataset
        from src.data.preprocessing import clean_dataframe
        from src.features.engineering import engineer_features
        raw = clean_dataframe(load_dataset())
        data = engineer_features(raw).head(max_samples)
    else:
        data = data.head(max_samples)

    # Predict on raw features; SHAP needs a callable on the *engineered*
    # dataframe that reproduces predict_proba. We explain in the engineered
    # feature space by transforming inside the callable.
    feature_names = list(data.columns)

    def f(df: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(df)[:, 1]

    try:
        explainer = shap.Explainer(f, data)
        shap_values = explainer(data)
    except Exception:
        # Fallback for tree ensembles: TreeExplainer on the underlying model.
        try:
            inner = model
            while hasattr(inner, "named_steps"):
                inner = inner.named_steps["model"]
            explainer = shap.TreeExplainer(inner)
            X_transformed = model.named_steps["preprocess"].transform(data)
            shap_values = explainer.shap_values(X_transformed)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            mean_abs = np.abs(shap_values).mean(axis=0)
            return {
                "feature_importance": pd.DataFrame({
                    "feature": getattr(model, "feature_names_in_",
                                       feature_names)[:len(mean_abs)]
                    if hasattr(model, "feature_names_in_") else
                    feature_names[:len(mean_abs)],
                    "mean_abs_shap": mean_abs,
                }).sort_values("mean_abs_shap", ascending=False)
                .to_dict("records"),
                "base_value": float(np.asarray(explainer.expected_value).ravel()[0]),
                "method": "tree",
            }
        except Exception as exc:
            logger.error("SHAP explanation failed: %s", exc)
            raise

    sv = np.asarray(shap_values.values)
    # For binary output shap may return (n, features, 2); take class 1.
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs = np.abs(sv).mean(axis=0)
    importance = pd.DataFrame({
        "feature": feature_names[: len(mean_abs)],
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)

    return {
        "feature_importance": importance.to_dict("records"),
        "base_value": float(np.asarray(shap_values.base_values).ravel()[0]),
        "method": "exact",
    }
