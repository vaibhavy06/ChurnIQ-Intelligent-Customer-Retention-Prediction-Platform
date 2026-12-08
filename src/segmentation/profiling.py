"""Cluster profiling: describe each segment with interpretable stats.

Business labels are assigned only after inspecting cluster characteristics
(medians of tenure, charges, services, churn rate).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

PROFILE_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "avg_monthly_charge", "is_month_to_month", "auto_payment",
    "has_internet", "is_long_contract",
]


def profile_clusters(df: pd.DataFrame, labels: np.ndarray,
                     churn_col: str | None = None) -> pd.DataFrame:
    """Summarise each cluster with medians/means and churn rate."""
    work = df.copy()
    work["cluster"] = labels
    rows = []
    for cid, g in work.groupby("cluster"):
        row: dict = {"cluster": int(cid), "size": int(len(g))}
        for col in PROFILE_COLS:
            if col in g.columns:
                vals = pd.to_numeric(g[col], errors="coerce")
                row[f"{col}_median"] = float(vals.median())
        if churn_col and churn_col in g.columns:
            row["churn_rate"] = float(
                (g[churn_col] == "Yes").mean()
                if g[churn_col].dtype == object else g[churn_col].mean())
        if "churn_probability" in g.columns:
            row["mean_churn_prob"] = float(g["churn_probability"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def label_clusters(profile: pd.DataFrame) -> pd.DataFrame:
    """Assign interpretable business labels based on cluster stats.

    Heuristic labelling — inspect the profile before trusting labels.
    """
    labels = {}
    for _, r in profile.iterrows():
        cid = int(r["cluster"])
        tenure = r.get("tenure_median", 0)
        charge = r.get("MonthlyCharges_median", 0)
        services = r.get("num_services_median", 0)
        churn = r.get("churn_rate", r.get("mean_churn_prob", 0))

        if churn and churn > 0.5:
            labels[cid] = "High-risk customers"
        elif tenure and tenure < 12:
            labels[cid] = "New customers"
        elif charge and charge > 80 and services and services >= 4:
            labels[cid] = "High-value engaged"
        elif charge and charge < 45:
            labels[cid] = "Price-sensitive"
        elif tenure and tenure > 36:
            labels[cid] = "Loyal long-tenure"
        else:
            labels[cid] = "Standard"
    profile = profile.copy()
    profile["segment_label"] = profile["cluster"].map(labels)
    return profile
