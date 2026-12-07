import streamlit as st

from src.submission.client import ClaimsApiClient
from ui import adjuster, claimant

st.set_page_config(
    page_title="Insurance Claims Automation",
    page_icon="🛡️",
    layout="wide",
)

st.title("Insurance Claims Automation")

st.caption(
    "Intelligent document processing, damage assessment and risk-based claim routing"
)

with st.sidebar:
    st.header("Workspace")

    page = st.radio(
        "Select interface",
        ["Claimant portal", "Adjuster dashboard"],
    )

    st.divider()

    st.caption("AWS-powered insurance claims automation")

    st.info("Demonstration environment — synthetic data only")

try:
    client = ClaimsApiClient()
except (ValueError, RuntimeError) as exc:
    st.error(f"API configuration error: {type(exc).__name__}")
    st.stop()

if page == "Claimant portal":
    claimant.render(client)
else:
    adjuster.render(client)
