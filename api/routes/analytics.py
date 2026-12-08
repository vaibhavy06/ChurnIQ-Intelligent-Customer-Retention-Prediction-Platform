"""Portfolio analytics endpoints for the web frontend."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter

from src.business.clv import estimate_clv, portfolio_exposure
from src.models.predict import predict
from src.utils.logging import get_logger

router = APIRouter(prefix="/analytics", tags=["analytics"])
logger = get_logger(__name__)

_OVERVIEW_CACHE: dict | None = None


def _compute_overview() -> dict:
    """Compute portfolio KPIs from the reference dataset + active model.

    Cached in-process; recomputed on restart or model change.
    """
    global _OVERVIEW_CACHE
    if _OVERVIEW_CACHE is not None:
        return _OVERVIEW_CACHE

    from src.data.ingestion import load_dataset
    from src.data.preprocessing import clean_dataframe
    from src.features.engineering import engineer_features

    raw = clean_dataframe(load_dataset())
    df = engineer_features(raw)
    pred_df = predict(df)
    pred_df["Churn"] = df.get("Churn")

    clv = estimate_clv(pred_df.assign(
        churn_probability=pred_df["churn_probability"]))
    pred_df = pred_df.join(clv[["estimated_customer_value",
                               "potential_financial_exposure"]])

    risk_counts = pred_df["risk_level"].value_counts().to_dict()
    observed_churn = float((pred_df["Churn"] == "Yes").mean()) \
        if "Churn" in pred_df.columns else None
    exposure = portfolio_exposure(clv.assign(
        risk_level=pred_df["risk_level"]))

    # Risk distribution histogram (10 buckets over [0,1])
    probs = pred_df["churn_probability"].astype(float)
    binned = pd.cut(probs, bins=10, range=(0.0, 1.0))
    counts_series = binned.value_counts().sort_index()
    intervals = list(counts_series.index)
    risk_dist = {
        "labels": [f"{iv.left:.1f}-{iv.right:.1f}" for iv in intervals],
        "counts": [int(v) for v in counts_series.tolist()],
    }

    _OVERVIEW_CACHE = {
        "total_customers": int(len(pred_df)),
        "predicted_high_risk": int((pred_df["risk_level"] == "HIGH").sum()),
        "predicted_medium_risk": int((pred_df["risk_level"] == "MEDIUM").sum()),
        "predicted_low_risk": int((pred_df["risk_level"] == "LOW").sum()),
        "observed_churn_rate": observed_churn,
        "risk_distribution": risk_dist,
        "estimated_total_value": exposure["total_estimated_value"],
        "total_revenue_at_risk": exposure["total_revenue_at_risk"],
        "high_risk_exposure": exposure["high_risk_exposure"],
        "model_version": str(pred_df["model_version"].iloc[0]),
        "note": "Predictions are model outputs on the reference dataset, "
                "not observed production churn.",
    }
    return _OVERVIEW_CACHE


@router.get("/overview")
def overview():
    try:
        return _compute_overview()
    except Exception as exc:
        logger.exception("Overview computation failed")
        return {"error": str(exc), "status": "unavailable"}


@router.post("/refresh")
def refresh():
    """Force recomputation of cached analytics (admin use)."""
    global _OVERVIEW_CACHE
    _OVERVIEW_CACHE = None
    return {"status": "cache_cleared"}
