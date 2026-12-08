"""Threshold optimisation and cost-sensitive evaluation.

Thresholds are selected on *validation* data only, never on the test set.
The cost model uses configurable business assumptions from config.yaml;
it estimates decision cost, not realised business outcomes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def candidate_thresholds(y_prob: np.ndarray, n: int = 101) -> np.ndarray:
    """Return a grid of candidate thresholds covering the probability range."""
    lo = max(0.05, float(np.percentile(y_prob, 1)) - 0.05)
    hi = min(0.95, float(np.percentile(y_prob, 99)) + 0.05)
    return np.linspace(lo, hi, n)


def expected_cost(y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
                  cost_losing: float, cost_contact: float,
                  cost_discount: float, retention_lift: float) -> float:
    """Expected cost of the intervene-if-p>=threshold policy.

    For each customer:
      - churner not contacted  -> cost_losing
      - churner contacted      -> cost_contact + cost_discount*(1-lift)
      - non-churner contacted  -> cost_contact + cost_discount
      - non-churner not contacted -> 0
    """
    y_pred = y_prob >= threshold
    y = y_true.astype(bool)
    cost = np.zeros(len(y))
    contact_churner = y_pred & y
    miss_churner = ~y_pred & y
    contact_nonchurn = y_pred & ~y

    cost[contact_churner] = cost_contact + cost_discount * (1 - retention_lift)
    cost[miss_churner] = cost_losing
    cost[contact_nonchurn] = cost_contact + cost_discount
    return float(cost.sum() / len(y))


def optimise_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                       metric: str = "f1", min_recall: float = 0.0,
                       cost_config: dict[str, float] | None = None,
                       ) -> dict[str, Any]:
    """Select the best threshold on validation data.

    ``metric`` is one of ``f1``, ``precision_recall`` or ``cost``.
    Returns the chosen threshold plus a full threshold sweep table.
    """
    thresholds = candidate_thresholds(y_prob)
    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        row = {"threshold": float(t), "precision": float(prec),
               "recall": float(rec), "f1": float(f1)}
        if cost_config:
            row["expected_cost"] = expected_cost(
                y_true, y_prob, t,
                cost_config["cost_of_losing_customer"],
                cost_config["cost_of_contact"],
                cost_config["cost_of_discount"],
                cost_config["expected_retention_lift"])
        rows.append(row)

    valid = [r for r in rows if r["recall"] >= min_recall] or rows
    if metric == "cost" and cost_config:
        best = min(valid, key=lambda r: r["expected_cost"])
    elif metric == "precision_recall":
        best = max(valid, key=lambda r: r["precision"] * r["recall"])
    else:
        best = max(valid, key=lambda r: r["f1"])

    return {"threshold": best["threshold"], "metric": metric,
            "selection_stats": best, "sweep": rows}


def risk_level(prob: float,
               bands: tuple[float, float] = (0.3, 0.6)) -> str:
    """Map a churn probability to LOW / MEDIUM / HIGH risk."""
    if prob >= bands[1]:
        return "HIGH"
    if prob >= bands[0]:
        return "MEDIUM"
    return "LOW"
