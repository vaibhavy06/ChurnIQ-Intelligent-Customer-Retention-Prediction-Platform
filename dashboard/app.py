"""ChurnIQ Streamlit dashboard entry point."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="ChurnIQ",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    h1 { font-weight: 700; letter-spacing: -0.5px; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("ChurnIQ")
st.sidebar.caption("Intelligent Customer Retention Platform")

page = st.sidebar.radio(
    "Navigate",
    ["Executive Overview", "Customer Intelligence", "Model Intelligence",
     "Retention Intelligence", "MLOps Monitoring"],
)

PAGES = {
    "Executive Overview": "dashboard.pages.overview",
    "Customer Intelligence": "dashboard.pages.customer_intel",
    "Model Intelligence": "dashboard.pages.model_intel",
    "Retention Intelligence": "dashboard.pages.retention_intel",
    "MLOps Monitoring": "dashboard.pages.mlops",
}

import importlib

importlib.import_module(PAGES[page])
