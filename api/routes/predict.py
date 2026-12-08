"""Prediction endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_model
from api.schemas import (
    BatchPredictRequest,
    PredictionResponse,
    PredictRequest,
)
from database.models import Prediction, PredictionHistory
from src.business.clv import estimate_clv
from src.models.predict import predict
from src.utils.logging import get_logger

router = APIRouter(prefix="/predict", tags=["prediction"])
logger = get_logger(__name__)


def _to_frame(customers: list) -> pd.DataFrame:
    return pd.DataFrame([c.model_dump() for c in customers])


def _enrich(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Add CLV/exposure columns to a predictions dataframe."""
    clv = estimate_clv(pred_df.assign(
        churn_probability=pred_df["churn_probability"]))
    pred_df["estimated_customer_value"] = clv["estimated_customer_value"]
    pred_df["potential_financial_exposure"] = clv[
        "potential_financial_exposure"]
    return pred_df


def _persist(session: Session, pred_df: pd.DataFrame,
             endpoint: str, model: dict) -> None:
    for _, row in pred_df.iterrows():
        session.add(Prediction(
            customer_id=str(row.get("customer_id", "UNKNOWN")),
            churn_probability=float(row["churn_probability"]),
            churn_predicted=bool(row["churn_predicted"]),
            risk_level=str(row["risk_level"]),
            threshold=float(row.get("decision_threshold", 0.5)),
            model_name=model.get("name", "unknown"),
            model_version=str(row.get("model_version", "unknown")),
            top_risk_factors=None,
            estimated_value=(float(row["estimated_customer_value"])
                             if pd.notna(row.get("estimated_customer_value"))
                             else None),
        ))
    session.add(PredictionHistory(
        endpoint=endpoint,
        n_records=int(len(pred_df)),
        model_version=str(pred_df["model_version"].iloc[0])
        if len(pred_df) else "unknown",
    ))


@router.post("", response_model=PredictionResponse)
def predict_one(req: PredictRequest, session: Session = Depends(get_db),
                 model=Depends(get_model)):
    df = _to_frame([req.customer])
    if not df["customerID"].notna().any():
        df["customerID"] = ["UNKNOWN"]
    try:
        pred_df = predict(df, model_payload=model)
        pred_df = _enrich(pred_df)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(500, f"Prediction failed: {exc}") from exc

    row = pred_df.iloc[0]
    _persist(session, pred_df, "/predict", model)

    factors = [f["feature"] for f in
               (row.get("top_risk_factors") or [])][:5] \
        if isinstance(row.get("top_risk_factors"), list) else []
    return PredictionResponse(
        customer_id=str(row["customer_id"]),
        churn_probability=float(row["churn_probability"]),
        churn_predicted=bool(row["churn_predicted"]),
        risk_level=str(row["risk_level"]),
        model_version=str(row["model_version"]),
        decision_threshold=float(row["decision_threshold"]),
        top_risk_factors=factors,
        estimated_customer_value=(float(row["estimated_customer_value"])
                                  if pd.notna(row["estimated_customer_value"])
                                  else None),
        potential_financial_exposure=(
            float(row["potential_financial_exposure"])
            if pd.notna(row["potential_financial_exposure"]) else None),
    )


@router.post("/batch")
def predict_batch(req: BatchPredictRequest,
                  session: Session = Depends(get_db),
                  model=Depends(get_model)):
    df = _to_frame(req.customers)
    try:
        pred_df = predict(df, model_payload=model)
        pred_df = _enrich(pred_df)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(500, f"Batch prediction failed: {exc}") from exc

    _persist(session, pred_df, "/predict/batch", model)
    return {
        "count": int(len(pred_df)),
        "model_version": str(pred_df["model_version"].iloc[0]),
        "predictions": pred_df[[
            "customer_id", "churn_probability", "churn_predicted",
            "risk_level", "estimated_customer_value",
            "potential_financial_exposure"]].to_dict("records"),
    }
