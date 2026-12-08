"""Model intelligence page: metrics, curves, calibration, versions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Model Intelligence", layout="wide")
st.title("Model Intelligence")

REPORTS = Path("reports")
comp_path = REPORTS / "model_comparison.csv"
results_path = REPORTS / "training_results.json"

# --- Model comparison -----------------------------------------------------
if comp_path.exists():
    comp = pd.read_csv(comp_path)
    st.subheader("Model comparison (test set)")
    st.dataframe(comp.style.highlight_max(subset=[
        c for c in comp.columns if c not in ("model",)], axis=0),
        use_container_width=True)
else:
    st.info("No training results yet. Run `python -m src.models.train`.")
    comp = None

# --- Curves from training_results.json ------------------------------------
if results_path.exists():
    results = json.loads(results_path.read_text(encoding="utf-8"))
    model_names = [k for k, v in results.items() if "metrics" in v]
    if model_names:
        sel = st.selectbox("Inspect model", model_names)
        metrics = results[sel]["metrics"]

        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
        m2.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.4f}")
        m3.metric("Brier", f"{metrics.get('brier', 0):.4f}")

        left, right = st.columns(2)
        with left:
            roc = metrics.get("roc_curve", {})
            if roc:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"],
                                         name="ROC"))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                                         name="Random", line=dict(dash="dash")))
                fig.update_layout(title=f"ROC — {sel}",
                                  xaxis_title="FPR", yaxis_title="TPR")
                st.plotly_chart(fig, use_container_width=True)
        with right:
            pr = metrics.get("pr_curve", {})
            if pr:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"],
                                         name="PR"))
                fig.update_layout(title=f"Precision-Recall — {sel}",
                                  xaxis_title="Recall", yaxis_title="Precision")
                st.plotly_chart(fig, use_container_width=True)

        cal = metrics.get("calibration", {})
        if cal:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cal["prob_pred"], y=cal["prob_true"],
                                     mode="lines+markers", name="Calibration"))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                                     name="Perfect", line=dict(dash="dash")))
            fig.update_layout(title=f"Calibration — {sel}",
                              xaxis_title="Predicted prob",
                              yaxis_title="Observed freq")
            st.plotly_chart(fig, use_container_width=True)

        cm = metrics.get("confusion_matrix")
        if cm:
            st.subheader("Confusion matrix")
            st.write(pd.DataFrame(cm, index=["Actual 0", "Actual 1"],
                                  columns=["Pred 0", "Pred 1"]))

        st.caption(f"Decision threshold (validation-selected): "
                   f"{results[sel].get('threshold')}")

# --- Model version / artifacts ---------------------------------------------
st.subheader("Model artifacts")
manifest = Path("artifacts/models/manifest.json")
if manifest.exists():
    st.json(json.loads(manifest.read_text(encoding="utf-8")))
else:
    st.info("No model manifest found.")
