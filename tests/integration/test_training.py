"""Training pipeline smoke test on a small synthetic slice."""

import numpy as np
import pandas as pd

from src.data.preprocessing import clean_dataframe
from src.models.evaluate import compute_metrics
from src.models.model_factory import build_model
from src.models.train import prepare_data
from src.utils.config import get_config


def _synthetic_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    monthly = rng.uniform(20, 110, n)
    churn = (rng.random(n) < 0.25).astype(int)
    return pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": rng.choice(
            ["Month-to-month", "One year", "Two year"], n,
            p=[0.55, 0.2, 0.25]),
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": monthly,
        "TotalCharges": monthly * tenure,
        "Churn": np.where(churn == 1, "Yes", "No"),
    })


def test_prepare_data_split():
    df = clean_dataframe(_synthetic_df())
    cfg = get_config()
    Xtr, ytr, Xv, yv, Xte, yte = prepare_data(df, cfg)
    total = len(Xtr) + len(Xv) + len(Xte)
    assert total == len(df)
    assert set(ytr.unique()) <= {0, 1}


def test_logistic_model_trains():
    cfg = get_config()
    Xtr, ytr, Xv, yv, Xte, yte = prepare_data(
        clean_dataframe(_synthetic_df(400)), cfg)
    model = build_model("logistic_regression", random_state=42)
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    m = compute_metrics(yte.to_numpy(), prob)
    assert 0 <= m["roc_auc"] <= 1
