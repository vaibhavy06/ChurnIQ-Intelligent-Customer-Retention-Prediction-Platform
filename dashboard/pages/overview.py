"""ChurnIQ executive overview dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.common import load_predictions_df

st.set_page_config(page_title="Executive Overview", layout="wide")

st.title("Executive Overview")
st.caption("Portfolio-level churn risk intelligence. Predictions are model "
           "outputs, not observed churn.")

df = load_predictions_df()

# --- KPI cards ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total customers", f"{len(df):,}")
with col2:
    high_risk = (df["risk_level"] == "HIGH").sum() if "risk_level" in df else 0
    st.metric("Predicted high-risk", f"{int(high_risk):,}")
with col3:
    if "Churn" in df.columns:
        observed = (df["Churn"] == "Yes").mean() * 100
        st.metric("Observed churn rate", f"{observed:.1f}%")
with col4:
    if "potential_financial_exposure" in df.columns:
        exposure = pd.to_numeric(
            df["potential_financial_exposure"], errors="coerce").sum()
        st.metric("Est. revenue at risk", f"${exposure:,.0f}")

# --- Charts -------------------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Churn risk distribution")
    if "risk_level" in df.columns:
        counts = df["risk_level"].value_counts().reindex(
            ["LOW", "MEDIUM", "HIGH"], fill_value=0)
        fig = px.bar(x=counts.index, y=counts.values,
                     labels={"x": "Risk level", "y": "Customers"},
                     color=counts.index,
                     color_discrete_map={"LOW": "#2ecc71", "MEDIUM": "#f39c12",
                                         "HIGH": "#e74c3c"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Churn probability distribution")
    if "churn_probability" in df.columns:
        fig = px.histogram(df, x="churn_probability", nbins=40,
                           labels={"churn_probability": "P(churn)"})
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

# Segment overview
st.subheader("Customer segments")
try:
    from src.segmentation.clustering import fit_kmeans
    from src.segmentation.profiling import label_clusters, profile_clusters
    km = fit_kmeans(df)
    prof = profile_clusters(df.assign(
        churn_target=(df.get("Churn") == "Yes").astype(int)
        if "Churn" in df.columns else 0),
        km["labels"], churn_col="churn_target")
    prof = label_clusters(prof)
    st.dataframe(prof[["cluster", "segment_label", "size", "tenure_median",
                       "MonthlyCharges_median", "churn_rate"]],
                 use_container_width=True)
except Exception as exc:
    st.info(f"Segmentation unavailable: {exc}")

st.caption("All figures are computed from the trained model and dataset. "
           "Estimated values are heuristics, not validated financial metrics.")
