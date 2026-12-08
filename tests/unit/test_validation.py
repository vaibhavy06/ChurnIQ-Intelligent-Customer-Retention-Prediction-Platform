import pandas as pd
import pytest

from src.data.preprocessing import clean_dataframe
from src.data.validation import (
    ValidationError,
    validate_dataframe,
    validate_or_raise,
)


def _mini_df(**overrides):
    base = {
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
        "TotalCharges": ["29.85", "1083.3"],
        "Churn": ["No", "Yes"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_valid_df_passes():
    report = validate_dataframe(_mini_df())
    assert report.is_valid, report.errors


def test_missing_column_fails():
    df = _mini_df().drop(columns=["Contract"])
    report = validate_dataframe(df)
    assert not report.is_valid
    assert any("Contract" in e for e in report.errors)


def test_duplicate_customer_id_fails():
    df = _mini_df()
    df.loc[1, "customerID"] = "C1"
    report = validate_dataframe(df)
    assert not report.is_valid
    assert any("duplicate customerID" in e for e in report.errors)


def test_invalid_categorical_fails():
    df = _mini_df()
    df.loc[0, "Contract"] = "Bogus"
    report = validate_dataframe(df)
    assert not report.is_valid


def test_negative_charge_fails():
    df = _mini_df()
    df.loc[0, "MonthlyCharges"] = -5
    report = validate_dataframe(df)
    assert not report.is_valid


def test_empty_df_fails():
    report = validate_dataframe(pd.DataFrame())
    assert not report.is_valid


def test_validate_or_raise_raises():
    with pytest.raises(ValidationError):
        validate_or_raise(_mini_df().drop(columns=["Churn"]))


def test_total_charges_blank_cleaned():
    df = _mini_df()
    df.loc[0, "TotalCharges"] = " "
    out = clean_dataframe(df)
    assert out.loc[0, "TotalCharges"] == 0.0
    assert out.loc[1, "churn_target"] == 1
    assert out.loc[0, "churn_target"] == 0
