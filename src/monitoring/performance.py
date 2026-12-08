"""Model performance monitoring on labelled data."""

from __future__ import annotations

import numpy as np

from src.models.evaluate import compute_metrics
from src.utils.config import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_window(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5,
                    reference_metrics: dict | None = None) -> dict:
    """Evaluate performance on a monitoring window and compare to baseline."""
    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_prob),
                              threshold=threshold)
    result = {"metrics": metrics, "n": int(len(y_true))}
    if reference_metrics and "roc_auc" in reference_metrics:
        drop = reference_metrics["roc_auc"] - metrics["roc_auc"]
        limit = get_config()["monitoring"]["performance_drop_threshold"]
        result["auc_drop"] = float(drop)
        result["status"] = "alert" if drop > limit else "ok"
        result["reference_metrics"] = reference_metrics
    else:
        result["status"] = "ok"
        result["note"] = "No reference metrics supplied; baseline comparison skipped."
    return result
