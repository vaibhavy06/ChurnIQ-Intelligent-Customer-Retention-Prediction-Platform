"""Customer lookup, explanation and recommendation endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_model
from api.schemas import CustomerFeatures
from database.models import Customer, Prediction
from src.business.clv import estimate_clv
from src.explainability.customer_explanation import explain_customer
from src.models.predict import predict
from src.retention.rules import recommend_for_customer
from src.utils.logging import get_logger

router = APIRouter(prefix="/customers", tags=["customers"])
logger = get_logger(__name__)


def _latest_prediction(session: Session, customer_id: str):
    return session.execute(
        select(Prediction)
        .where(Prediction.customer_id == customer_id)
        .order_by(Prediction.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()


@router.get("/{customer_id}")
def get_customer(customer_id: str,
                 session: Session = Depends(get_db)):
    cust = session.execute(
        select(Customer).where(Customer.customer_id == customer_id)
    ).scalar_one_or_none()
    pred = _latest_prediction(session, customer_id)
    if not cust and not pred:
        raise HTTPException(404, f"Customer '{customer_id}' not found")
    return {
        "customer_id": customer_id,
        "profile": cust.attributes if cust and cust.attributes else {},
        "latest_prediction": (
            {
                "churn_probability": pred.churn_probability,
                "risk_level": pred.risk_level,
                "model_version": pred.model_version,
                "created_at": pred.created_at.isoformat(),
            } if pred else None),
    }


@router.post("/{customer_id}/score")
def score_customer(customer_id: str, features: CustomerFeatures,
                   session: Session = Depends(get_db),
                   model=Depends(get_model)):
    """Score a customer from submitted features and persist the result."""
    df = pd.DataFrame([{**features.model_dump(),
                        "customerID": customer_id}])
    pred_df = predict(df, model_payload=model)
    row = pred_df.iloc[0]
    clv = estimate_clv(pred_df.assign(
        churn_probability=pred_df["churn_probability"]))
    session.add(Prediction(
        customer_id=customer_id,
        churn_probability=float(row["churn_probability"]),
        churn_predicted=bool(row["churn_predicted"]),
        risk_level=str(row["risk_level"]),
        threshold=float(row["decision_threshold"]),
        model_name=model.get("name", "unknown"),
        model_version=str(row["model_version"]),
        estimated_value=float(clv["estimated_customer_value"].iloc[0]),
    ))
    return {
        "customer_id": customer_id,
        "churn_probability": float(row["churn_probability"]),
        "risk_level": str(row["risk_level"]),
        "model_version": str(row["model_version"]),
    }


@router.get("/{customer_id}/explanation")
def customer_explanation(customer_id: str,
                         features: CustomerFeatures = Depends(),
                         session: Session = Depends(get_db),
                         model=Depends(get_model)):
    """SHAP explanation for a customer.

    Provide the customer's feature vector as query parameters (all fields
    of CustomerFeatures are optional query params). Because the Telco
    dataset is static, explanations require the customer's features.
    """
    cust = session.execute(
        select(Customer).where(Customer.customer_id == customer_id)
    ).scalar_one_or_none()
    feat = features
    if cust and cust.attributes and all(
            v is None for v in feat.model_dump().values()):
        feat = CustomerFeatures(**cust.attributes)
    if all(v is None for v in feat.model_dump().values()):
        raise HTTPException(
            400, "Customer features required for explanation. Provide the "
                 "customer feature vector as query parameters.")
    row = {**feat.model_dump(), "customerID": customer_id}
    try:
        return explain_customer(row, model_payload=model)
    except Exception as exc:
        logger.exception("Explanation failed for %s", customer_id)
        raise HTTPException(500, f"Explanation failed: {exc}") from exc


@router.get("/{customer_id}/recommendations")
def customer_recommendations(customer_id: str,
                             features: CustomerFeatures = Depends(),
                             session: Session = Depends(get_db),
                             model=Depends(get_model)):
    cust = session.execute(
        select(Customer).where(Customer.customer_id == customer_id)
    ).scalar_one_or_none()
    feat = features
    if cust and cust.attributes and all(
            v is None for v in feat.model_dump().values()):
        feat = CustomerFeatures(**cust.attributes)
    if all(v is None for v in feat.model_dump().values()):
        raise HTTPException(
            400, "Customer features required for recommendations. Provide "
                 "the customer feature vector as query parameters.")
    df = pd.DataFrame([{**feat.model_dump(), "customerID": customer_id}])
    pred_df = predict(df, model_payload=model)
    row = pred_df.iloc[0]
    clv = estimate_clv(pred_df.assign(
        churn_probability=pred_df["churn_probability"]))
    exposure = float(clv["potential_financial_exposure"].iloc[0])
    return recommend_for_customer(
        {**feat.model_dump(), "customerID": customer_id},
        float(row["churn_probability"]), str(row["risk_level"]),
        exposure=exposure)
