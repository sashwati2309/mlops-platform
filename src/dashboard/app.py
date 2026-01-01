import streamlit as st
from pathlib import Path

REPORTS_DIR = Path("reports")

st.set_page_config(
    page_title="Model Drift Dashboard",
    layout="wide"
)

st.title("📊 Model Drift Monitoring")

if not REPORTS_DIR.exists():
    st.error("No drift reports directory found.")
    st.stop()

reports = sorted(
    REPORTS_DIR.glob("drift_report_*.html"),
    reverse=True
)

if not reports:
    st.warning("No drift reports available.")
    st.stop()

selected_report = st.selectbox(
    "Select drift report:",
    reports,
    format_func=lambda p: p.name
)

with selected_report.open("r", encoding="utf-8") as f:
    html_content = f.read()

st.components.v1.html(
    html_content,
    height=800,
    scrolling=True
)
