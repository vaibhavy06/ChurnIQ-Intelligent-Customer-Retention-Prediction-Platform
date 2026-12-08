"""Shared dashboard helpers: API client + data access."""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_BASE = os.environ.get("CHURNIQ_API_URL", "http://localhost:8000")


def api_get(path: str, params: dict | None = None,
            timeout: int = 15) -> dict | list | None:
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_post(path: str, payload: dict, timeout: int = 60) -> dict | None:
    try:
        r = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_alive() -> bool:
    return api_get("/health") is not None


def load_full_dataset() -> pd.DataFrame:
    """Load + engineer the reference dataset for local analytics."""
    from src.data.ingestion import load_dataset
    from src.data.preprocessing import clean_dataframe
    from src.features.engineering import engineer_features
    raw = clean_dataframe(load_dataset())
    df = engineer_features(raw)
    return df


def load_predictions_df() -> pd.DataFrame:
    """Return dataset joined with model predictions (cached)."""
    if "preds_df" in st.session_state:
        return st.session_state["preds_df"]
    from src.models.predict import predict
    df = load_full_dataset()
    try:
        pred_df = predict(df)
        pred_df["Churn"] = df.get("Churn")
        st.session_state["preds_df"] = pred_df
        return pred_df
    except Exception:
        df["churn_probability"] = None
        df["risk_level"] = None
        st.session_state["preds_df"] = df
        return df
