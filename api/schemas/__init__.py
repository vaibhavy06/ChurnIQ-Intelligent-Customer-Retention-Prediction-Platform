"""Pydantic schemas for the ChurnIQ API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Subset of Telco features accepted for prediction."""

    customerID: str | None = None
    gender: str | None = None
    SeniorCitizen: int | None = None
    Partner: str | None = None
    Dependents: str | None = None
    tenure: float | None = None
    PhoneService: str | None = None
    MultipleLines: str | None = None
    InternetService: str | None = None
    OnlineSecurity: str | None = None
    OnlineBackup: str | None = None
    DeviceProtection: str | None = None
    TechSupport: str | None = None
    StreamingTV: str | None = None
    StreamingMovies: str | None = None
    Contract: str | None = None
    PaperlessBilling: str | None = None
    PaymentMethod: str | None = None
    MonthlyCharges: float | None = None
    TotalCharges: float | None = None


class PredictRequest(BaseModel):
    customer: CustomerFeatures


class BatchPredictRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=500)


class RiskFactor(BaseModel):
    feature: str
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_predicted: bool
    risk_level: str
    model_version: str
    decision_threshold: float
    top_risk_factors: list[str]
    estimated_customer_value: float | None = None
    potential_financial_exposure: float | None = None
    contributions: list[RiskFactor] | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    database: str


class ModelInfoResponse(BaseModel):
    name: str
    version: str
    threshold: float
    calibrator: str
    artifact_path: str
    metrics: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    detail: str
    error_type: str | None = None
