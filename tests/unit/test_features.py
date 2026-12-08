import pandas as pd

from src.features.engineering import engineer_features, get_feature_columns
from src.features.transformers import build_preprocessor


def _df():
    return pd.DataFrame({
        "customerID": ["C1", "C2"],
        "gender": ["Male", "Female"],
        "SeniorCitizen": [0, 1],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "tenure": [1, 24],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["No phone service", "Yes"],
        "InternetService": ["DSL", "No"],
        "OnlineSecurity": ["No", "No internet service"],
        "OnlineBackup": ["Yes", "No internet service"],
        "DeviceProtection": ["No", "No internet service"],
        "TechSupport": ["No", "No internet service"],
        "StreamingTV": ["No", "No internet service"],
        "StreamingMovies": ["Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Credit card (automatic)"],
        "MonthlyCharges": [29.85, 56.95],
        "TotalCharges": [29.85, 1083.3],
        "Churn": ["No", "Yes"],
    })


def test_engineered_features_created():
    out = engineer_features(_df())
    for col in ["tenure_group", "num_services", "is_month_to_month",
                "auto_payment", "avg_monthly_charge", "has_internet"]:
        assert col in out.columns


def test_no_target_leakage():
    # Engineered frame keeps raw columns, but model feature selection
    # must exclude identifiers and targets.
    cols = get_feature_columns(_df())
    assert "customerID" not in cols
    assert "Churn" not in cols
    assert "churn_target" not in cols


def test_preprocessor_fit_transform():
    df = engineer_features(_df())
    cols = get_feature_columns(_df())
    X = df[cols]
    prep = build_preprocessor()
    Xt = prep.fit_transform(X)
    assert Xt.shape[0] == 2
    assert Xt.shape[1] > 0


def test_feature_columns_exclude_ids():
    cols = get_feature_columns(_df())
    assert "customerID" not in cols
    assert "Churn" not in cols
