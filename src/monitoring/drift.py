"""Drift detection.

Data drift  : change in input feature distributions (PSI per feature).
Prediction drift : change in model score distributions.
Concept drift   : requires labelled post-deployment data; we only *flag*
                  when labels are supplied, never claim detection otherwise.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return float("nan")
    breakpoints = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(breakpoints) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)
    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, 1)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, 1)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                  threshold: float | None = None) -> dict[str, Any]:
    """Compute per-feature PSI between reference and current data."""
    threshold = threshold or get_config()["monitoring"]["drift_alert_threshold"]
    results = []
    for col in reference.columns:
        if col not in current.columns:
            results.append({"feature": col, "psi": None,
                            "status": "missing_in_current"})
            continue
        ref = pd.to_numeric(reference[col], errors="coerce").dropna()
        cur = pd.to_numeric(current[col], errors="coerce").dropna()
        if ref.empty or cur.empty:
            score = float("nan")
        elif reference[col].dtype == object:
            # Categorical: compare value distributions via PSI on codes.
            cats = sorted(set(reference[col].dropna().unique()) |
                          set(current[col].dropna().unique()))
            ref_pct = reference[col].value_counts(normalize=True).reindex(
                cats, fill_value=0).values
            cur_pct = current[col].value_counts(normalize=True).reindex(
                cats, fill_value=0).values
            eps = 1e-4
            score = float(np.sum(
                (np.clip(cur_pct, eps, 1) - np.clip(ref_pct, eps, 1)) *
                np.log(np.clip(cur_pct, eps, 1) /
                       np.clip(ref_pct, eps, 1))))
        else:
            score = psi(ref.values, cur.values)
        status = ("alert" if np.isfinite(score) and score > threshold
                  else "ok" if np.isfinite(score) else "insufficient_data")
        results.append({"feature": col, "psi": score, "status": status})
    return {
        "drift_type": "data_drift",
        "threshold": threshold,
        "features": results,
        "n_alerts": sum(1 for r in results if r["status"] == "alert"),
    }


def prediction_drift(reference_probs: np.ndarray,
                     current_probs: np.ndarray,
                     threshold: float | None = None) -> dict[str, Any]:
    """Detect drift in the distribution of predicted churn probabilities."""
    threshold = threshold or get_config()["monitoring"][
        "prediction_drift_threshold"]
    score = psi(np.asarray(reference_probs), np.asarray(current_probs))
    return {
        "drift_type": "prediction_drift",
        "psi": float(score),
        "threshold": threshold,
        "status": "alert" if np.isfinite(score) and score > threshold else "ok",
        "reference_mean": float(np.nanmean(reference_probs)),
        "current_mean": float(np.nanmean(current_probs)),
    }


def concept_drift_check(y_true: np.ndarray, y_prob: np.ndarray,
                        reference_auc: float,
                        threshold: float | None = None) -> dict[str, Any]:
    """Assess concept drift ONLY when fresh labelled data is available.

    Without labels this function must not be called; callers should report
    'insufficient_data'. A drop in ROC-AUC beyond the threshold is flagged.
    """
    from sklearn.metrics import roc_auc_score

    threshold = threshold or get_config()["monitoring"][
        "performance_drop_threshold"]
    if y_true is None or len(np.unique(y_true)) < 2:
        return {"drift_type": "concept_drift", "status": "insufficient_data",
                "reason": "Labelled observations required."}
    auc = float(roc_auc_score(y_true, y_prob))
    drop = reference_auc - auc
    return {
        "drift_type": "concept_drift",
        "status": "alert" if drop > threshold else "ok",
        "current_auc": auc,
        "reference_auc": reference_auc,
        "auc_drop": float(drop),
        "threshold": threshold,
        "note": "Concept drift can only be assessed with labelled data.",
    }


def missing_value_report(df: pd.DataFrame) -> dict[str, Any]:
    """Missing/blank value rates per column."""
    rates = {}
    for col in df.columns:
        s = df[col]
        na = s.isna().mean()
        if s.dtype == object:
            blank = (s.astype(str).str.strip() == "") & s.notna()
            na = float((s.isna() | blank).mean())
        rates[col] = round(float(na), 4)
    threshold = get_config()["monitoring"]["missing_value_alert_threshold"]
    alerts = {k: v for k, v in rates.items() if v > threshold}
    return {"missing_rates": rates, "alerts": alerts,
            "status": "alert" if alerts else "ok"}
