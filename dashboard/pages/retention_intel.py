"""Retention intelligence page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.common import load_predictions_df

st.set_page_config(page_title="Retention Intelligence", layout="wide")
st.title("Retention Intelligence")

df = load_predictions_df()

# Enrich with CLV/exposure
if "churn_probability" in df.columns and df["churn_probability"].notna().any():
    from src.business.clv import estimate_clv
    clv = estimate_clv(df.assign(churn_probability=df["churn_probability"]))
    df = df.join(clv[["estimated_customer_value",
                      "potential_financial_exposure"]])

# --- Filters ---------------------------------------------------------------
if "risk_level" in df.columns:
    risks = st.multiselect("Risk levels",
                           ["LOW", "MEDIUM", "HIGH"],
                           default=["HIGH", "MEDIUM"])
    filtered = df[df["risk_level"].isin(risks)] if risks else df
else:
    filtered = df

if "potential_financial_exposure" in filtered.columns:
    filtered = filtered.sort_values("potential_financial_exposure",
                                    ascending=False)

st.subheader("Top customers by financial exposure")
show_cols = [c for c in [
    "customerID", "churn_probability", "risk_level", "tenure",
    "MonthlyCharges", "Contract", "estimated_customer_value",
    "potential_financial_exposure", "num_services"]
    if c in filtered.columns]
st.dataframe(filtered[show_cols].head(50), use_container_width=True)

# --- Intervention summary ----------------------------------------------------
st.subheader("Recommended interventions")
try:
    from src.retention.rules import RuleBasedRetentionPolicy
    policy = RuleBasedRetentionPolicy()
    high = filtered[filtered.get("risk_level", pd.Series("LOW")) == "HIGH"] \
        .head(25)
    counts = {}
    for _, r in high.iterrows():
        recs = policy.recommend(r, float(r.get("churn_probability", 0) or 0),
                                "HIGH")
        for rec in recs:
            counts[rec["intervention"]] = counts.get(rec["intervention"], 0) + 1
    if counts:
        st.bar_chart(pd.Series(counts).sort_values(ascending=False))
    else:
        st.info("No rule-based recommendations triggered for the current "
                "high-risk subset.")
except Exception as exc:
    st.warning(f"Recommendation engine unavailable: {exc}")

st.caption("Intervention costs and expected lift are configurable "
           "assumptions, not measured outcomes.")
