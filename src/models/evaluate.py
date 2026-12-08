"""Model evaluation metrics and visualisation data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5) -> dict[str, float]:
    """Compute the standard metric suite for a binary classifier."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
    }


def roc_curve_data(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist()}


def pr_curve_data(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    return {"precision": precision.tolist(), "recall": recall.tolist(),
            "thresholds": thresholds.tolist()}


def calibration_data(y_true: np.ndarray, y_prob: np.ndarray,
                     n_bins: int = 10) -> dict:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins,
                                             strategy="uniform")
    return {"prob_true": prob_true.tolist(), "prob_pred": prob_pred.tolist()}


def confusion_matrix_data(y_true: np.ndarray, y_prob: np.ndarray,
                          threshold: float = 0.5) -> list[list[int]]:
    y_pred = (y_prob >= threshold).astype(int)
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build a model comparison DataFrame from {name: metrics} dicts."""
    rows = []
    for name, m in results.items():
        row = {"model": name}
        row.update({k: m[k] for k in
                    ["accuracy", "precision", "recall", "f1", "roc_auc",
                     "pr_auc", "brier"] if k in m})
        rows.append(row)
    df = pd.DataFrame(rows)
    sort_col = "pr_auc" if "pr_auc" in df.columns else "roc_auc"
    return df.sort_values(sort_col, ascending=False).reset_index(drop=True)
