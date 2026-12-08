"""Customer intelligence page: search, profile, SHAP, recommendations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.common import api_alive, load_predictions_df

st.set_page_config(page_title="Customer Intelligence", layout="wide")
st.title("Customer Intelligence")

df = load_predictions_df()

# --- Batch prediction ----------------------------------------------------
with st.expander("Batch predict (CSV upload)"):
    up = st.file_uploader("Upload customer CSV", type=["csv"])
    if up is not None:
        batch = pd.read_csv(up)
        st.dataframe(batch.head())
        st.info("Batch scoring via API: POST /predict/batch")

# --- Customer search ------------------------------------------------------
if "customerID" in df.columns:
    ids = df["customerID"].tolist()
else:
    ids = [f"ROW_{i}" for i in range(len(df))]

query = st.selectbox("Select customer", ids[:500],
                     index=None, placeholder="Search customerID...")

if query:
    row = df[df["customerID"] == query].iloc[0] if "customerID" in df \
        else df.iloc[int(query.split("_")[1])]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Churn probability",
              f"{row.get('churn_probability', 0):.1%}")
    c2.metric("Risk level", row.get("risk_level", "UNKNOWN"))
    c3.metric("Tenure", f"{row.get('tenure', '—')} mo")
    c4.metric("Monthly charges", f"${row.get('MonthlyCharges', 0):.2f}")

    if "estimated_customer_value" in row:
        st.metric("Estimated customer value",
                  f"${row['estimated_customer_value']:,.0f}")

    # Profile table
    profile_cols = ["gender", "SeniorCitizen", "Partner", "Dependents",
                    "tenure", "PhoneService", "InternetService", "Contract",
                    "PaymentMethod", "MonthlyCharges", "TotalCharges",
                    "num_services", "is_month_to_month"]
    st.subheader("Profile")
    st.dataframe(pd.DataFrame(
        {c: [row.get(c)] for c in profile_cols if c in row.index}),
        use_container_width=True, hide_index=True)

    # Explanation + recommendations via API when available
    if api_alive():
        import requests
        base = "http://localhost:8000"
        try:
            feats = {c: (None if pd.isna(row.get(c)) else row.get(c))
                     for c in profile_cols}
            feats["customerID"] = query
            r = requests.get(
                f"{base}/customers/{query}/explanation",
                params={k: v for k, v in feats.items() if v is not None},
                timeout=60)
            if r.ok:
                expl = r.json()
                st.subheader("SHAP explanation")
                st.write(f"Model version: {expl.get('model_version')}")
                contrib = pd.DataFrame(expl.get("contributions", []))
                if not contrib.empty:
                    st.bar_chart(contrib.set_index("feature")["shap_value"])
                st.caption(expl.get("disclaimer", ""))
        except Exception as exc:
            st.warning(f"Explanation unavailable: {exc}")

        try:
            feats2 = {c: (None if pd.isna(row.get(c)) else row.get(c))
                      for c in profile_cols}
            r = requests.get(
                f"{base}/customers/{query}/recommendations",
                params={k: v for k, v in feats2.items() if v is not None},
                timeout=30)
            if r.ok:
                rec = r.json()
                st.subheader("Retention recommendations")
                for rec_item in rec.get("recommendations", []):
                    with st.container(border=True):
                        st.write(f"**{rec_item['intervention']}**")
                        st.caption(rec_item["reason"])
                        st.caption(f"Est. cost: ${rec_item['estimated_cost']:.0f}"
                                   f" | Evidence: {rec_item['evidence']}")
                st.caption(rec.get("limitations", ""))
        except Exception as exc:
            st.warning(f"Recommendations unavailable: {exc}")
    else:
        st.info("API not reachable — start `uvicorn api.main:app` for "
                "explanations and recommendations.")
