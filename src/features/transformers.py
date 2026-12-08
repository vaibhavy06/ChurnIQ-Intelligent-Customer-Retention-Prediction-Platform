"""Custom sklearn transformers for ChurnIQ feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns that are identifiers / targets and must never enter the model.
ID_COLUMNS = {"customerID"}
TARGET_COLUMNS = {"Churn", "churn_target"}
LEAK_COLUMNS = ID_COLUMNS | TARGET_COLUMNS

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered features to a raw Telco dataframe.

    All features are deterministic functions of raw columns available at
    prediction time. No target information is used.

    Engineered features:
    - ``tenure_group``            : ordinal bucket of tenure (months)
    - ``avg_monthly_charge``      : TotalCharges / max(tenure, 1)
    - ``total_charge_per_tenure`` : same as avg_monthly_charge (alias kept for
                                    readability in explanations)
    - ``num_services``            : count of subscribed add-on services
    - ``has_internet``            : InternetService != 'No'
    - ``has_phone``               : PhoneService == 'Yes'
    - ``is_month_to_month``       : Contract == 'Month-to-month'
    - ``is_long_contract``        : Contract in ('One year', 'Two year')
    - ``auto_payment``            : PaymentMethod contains '(automatic)'
    - ``paperless``               : PaperlessBilling == 'Yes'
    - ``senior``                  : SeniorCitizen == 1
    - ``charge_tenure_ratio``     : MonthlyCharges / (tenure + 1)
    - ``total_vs_expected``       : TotalCharges vs MonthlyCharges*tenure gap
    """

    SERVICE_COLS = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> pd.DataFrame:
        X = X.copy()
        tenure = pd.to_numeric(X.get("tenure", 0), errors="coerce").fillna(0)
        monthly = pd.to_numeric(X.get("MonthlyCharges", 0), errors="coerce").fillna(0)
        total = pd.to_numeric(X.get("TotalCharges", 0), errors="coerce").fillna(0)

        # Tenure buckets (ordinal, 0..4)
        X["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 6, 12, 24, 48, np.inf],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

        safe_tenure = tenure.clip(lower=1)
        X["avg_monthly_charge"] = total / safe_tenure
        X["total_charge_per_tenure"] = X["avg_monthly_charge"]
        X["charge_tenure_ratio"] = monthly / (tenure + 1)
        # Gap between expected and actual total charges (captures discounts/promos)
        X["total_vs_expected"] = total - monthly * tenure

        # Service engagement count: services explicitly subscribed ('Yes')
        service_count = pd.Series(0, index=X.index, dtype=int)
        for col in self.SERVICE_COLS:
            if col in X.columns:
                service_count += (X[col] == "Yes").astype(int)
        X["num_services"] = service_count

        X["has_internet"] = (X.get("InternetService", "No") != "No").astype(int)
        X["has_phone"] = (X.get("PhoneService", "No") == "Yes").astype(int)
        X["is_month_to_month"] = (X.get("Contract", "") == "Month-to-month").astype(int)
        X["is_long_contract"] = X.get("Contract", "").isin(
            ["One year", "Two year"]).astype(int)
        X["auto_payment"] = X.get("PaymentMethod", "").astype(str).str.contains(
            "automatic", case=False, na=False).astype(int)
        X["paperless"] = (X.get("PaperlessBilling", "No") == "Yes").astype(int)
        X["senior"] = pd.to_numeric(
            X.get("SeniorCitizen", 0), errors="coerce").fillna(0).astype(int)

        # NOTE: we intentionally keep all columns (including IDs/targets)
        # here. The downstream ColumnTransformer selects only declared
        # feature columns (remainder="drop"), so nothing leaks into the
        # model, while callers still need target columns for training.
        return X


ENGINEERED_NUMERIC = [
    "tenure_group", "avg_monthly_charge", "total_charge_per_tenure",
    "charge_tenure_ratio", "total_vs_expected", "num_services", "has_internet",
    "has_phone", "is_month_to_month", "is_long_contract", "auto_payment",
    "paperless", "senior",
]


def build_preprocessor() -> ColumnTransformer:
    """Build the sklearn ColumnTransformer used by all models.

    Numerical columns: median imputation + standard scaling.
    Categorical columns: most-frequent imputation + one-hot encoding.
    Engineered numeric features get median imputation + scaling too.
    """
    numeric = NUMERIC_FEATURES + ENGINEERED_NUMERIC
    categorical = CATEGORICAL_FEATURES + ["tenure_group"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
