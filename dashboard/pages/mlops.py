"""MLOps monitoring page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.common import api_alive, api_get

st.set_page_config(page_title="MLOps Monitoring", layout="wide")
st.title("MLOps Monitoring")

# --- Live drift via API ------------------------------------------------------
if api_alive():
    with st.spinner("Computing drift report..."):
        drift = api_get("/monitoring/drift", timeout=120)
    if drift and "error" not in drift:
        st.subheader("Data drift")
        dd = drift.get("data_drift", {})
        st.metric("Alerting features", dd.get("n_alerts", 0))
        feats = pd.DataFrame(dd.get("features", []))
        if not feats.empty:
            st.dataframe(
                feats.sort_values("psi", ascending=False,
                                  na_position="last").head(20),
                use_container_width=True)

        st.subheader("Prediction drift")
        pd_rep = drift.get("prediction_drift", {})
        c1, c2 = st.columns(2)
        c1.metric("PSI", f"{pd_rep.get('psi', float('nan')):.3f}")
        c2.metric("Status", pd_rep.get("status", "unknown").upper())

        st.subheader("Missing values")
        mv = drift.get("missing_values", {})
        st.write(f"Status: **{mv.get('status', 'unknown')}**")
        if mv.get("alerts"):
            st.warning(mv["alerts"])
    else:
        st.warning("Drift report unavailable.")
else:
    st.info("API not reachable — drift monitoring requires the backend "
            "(`uvicorn api.main:app`).")

# --- Stored reports -------------------------------------------------------------
st.subheader("Stored monitoring reports")
perf = api_get("/monitoring/performance") if api_alive() else None
if perf and "reports" in perf:
    reps = pd.DataFrame(perf["reports"])
    if not reps.empty:
        st.dataframe(reps[["id", "type", "status", "created_at"]],
                     use_container_width=True)
    if perf.get("alerts"):
        st.subheader("Alerts")
        st.dataframe(pd.DataFrame(perf["alerts"]), use_container_width=True)

# --- Retraining status ----------------------------------------------------------
st.subheader("Retraining")
status = api_get("/admin/retrain/status") if api_alive() else None
if status:
    st.write(status.get("note", ""))
    st.metric("Retrain recommended", status.get("retrain_recommended"))
else:
    st.info("Admin endpoints require CHURNIQ_ADMIN_TOKEN.")

st.caption("Concept drift cannot be reliably detected without labelled "
           "post-deployment observations. The static Telco dataset does not "
           "provide them.")
