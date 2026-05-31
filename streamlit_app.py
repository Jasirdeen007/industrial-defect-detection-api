from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8001").rstrip("/")

st.set_page_config(page_title="Steel Surface Defect Inspector", layout="wide")
st.title("Steel Surface Defect Inspector")


@st.cache_data(ttl=10)
def fetch_stats():
    response = requests.get(f"{API_URL}/stats", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=10)
def fetch_violations():
    response = requests.get(f"{API_URL}/violations", timeout=10)
    response.raise_for_status()
    return response.json()


def badge_style(recommendation: str) -> str:
    colors = {"PASS": "#17803d", "REVIEW": "#b55e00", "REJECT": "#b42318"}
    return colors.get(recommendation, "#404040")


with st.sidebar:
    st.subheader("Stats")
    st.caption(f"API: {API_URL}")
    try:
        stats = fetch_stats()
        st.metric("Total inspections", stats["total_inspections"])
        st.metric("Defect rate", f"{stats['defect_rate_percent']:.1f}%")
        st.metric("Top defect", stats["top_defect_class"] or "None")
    except requests.RequestException as exc:
        st.error(f"API unavailable: {exc}")

uploaded = st.file_uploader("Upload steel surface image", type=["jpg", "jpeg", "png"])

if uploaded:
    image_bytes = uploaded.getvalue()
    run_detection = st.button("Detect defects", type="primary")

    if not run_detection:
        st.image(image_bytes, caption="Selected image", use_container_width=True)
        st.stop()

    files = {"file": (uploaded.name, image_bytes, uploaded.type or "image/jpeg")}
    try:
        detect_response = requests.post(f"{API_URL}/detect", files=files, timeout=60)
        detect_response.raise_for_status()
        result = detect_response.json()

        annotated_response = requests.post(f"{API_URL}/annotated-image", files=files, timeout=60)
        annotated_response.raise_for_status()
        fetch_stats.clear()
        fetch_violations.clear()
    except requests.RequestException as exc:
        st.error(f"Detection request failed: {exc}")
        st.stop()

    left, right = st.columns(2)
    with left:
        st.image(image_bytes, caption="Original", use_container_width=True)
    with right:
        st.image(annotated_response.content, caption="Annotated", use_container_width=True)

    recommendation = result["recommendation"]
    st.markdown(
        f"<div style='display:inline-block;padding:0.35rem 0.7rem;border-radius:6px;"
        f"background:{badge_style(recommendation)};color:white;font-weight:700'>{recommendation}</div>",
        unsafe_allow_html=True,
    )
    st.write(f"Inference time: {result['inference_time_ms']:.2f} ms")

    if result["defects"]:
        st.dataframe(pd.DataFrame(result["defects"]), use_container_width=True)
    else:
        st.success("No defects detected.")

st.subheader("Violations Log")
try:
    violations = fetch_violations()
    st.dataframe(pd.DataFrame(violations), use_container_width=True)
except requests.RequestException:
    st.info("Start the API to view violation logs.")
