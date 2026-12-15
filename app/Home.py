import streamlit as st
from utils import apply_custom_theme, page_header, insight_card

st.set_page_config(
    page_title="Customer Intelligence | Decision Engine",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_custom_theme()

with st.sidebar:
    st.markdown("<div style='font-size:1.05rem;font-weight:750;color:#f3f4f5;padding:.35rem 0 1rem'>◈ &nbsp; CUSTOMER INTELLIGENCE</div>", unsafe_allow_html=True)
    st.caption("WORKSPACE")
    st.markdown("**Decision engine**")
    st.caption("Predict · Understand · Decide")
    st.divider()
    st.markdown("**About this platform**")
    st.caption("Randomized marketing experiment · Causal ML · Profit-aware targeting")

page_header(
    "Customer Intelligence & Causal Decision Engine",
    "Understand which customers to contact, which campaign to use and where marketing investment can create incremental value.",
    "DECISION INTELLIGENCE PLATFORM",
)

insight_card(
    "The business question",
    "A purchase prediction tells you who is likely to buy. Causal analysis estimates whose behaviour may change because of a campaign. The decision engine uses that difference to evaluate more selective, profit-aware targeting policies.",
)

st.subheader("Decision workflow")
steps = [
    ("01", "Executive overview", "Understand the randomized campaign outcomes and baseline metrics."),
    ("02", "Data quality & EDA", "Validate data integrity, covariate balance and outcome distributions."),
    ("03", "Customer segmentation", "Explore customer groups using pre-treatment behaviour."),
    ("04", "Conversion prediction", "Estimate purchase propensity; distinguish it from causal uplift."),
    ("05", "Uplift & causal analysis", "Estimate heterogeneous treatment effects and uplift ranking."),
    ("06", "Campaign optimisation", "Explore budget-constrained campaign allocation."),
    ("07", "Model evaluation", "Inspect predictive performance and feature attributions."),
    ("08", "Technical methodology", "Review assumptions, leakage controls and limitations."),
    ("09", "Policy evaluation", "Compare targeting policies on held-out randomized data."),
    ("10", "Executive intelligence", "Translate measured results into business opportunities and actions."),
]
for start in range(0, len(steps), 2):
    cols = st.columns(2, gap="medium")
    for col, (num, name, detail) in zip(cols, steps[start:start + 2]):
        with col:
            with st.container(border=True):
                st.markdown(f"<span style='color:#19b98a;font-size:.72rem;font-weight:750;letter-spacing:.1em'>{num}</span>", unsafe_allow_html=True)
                st.markdown(f"**{name}**")
                st.caption(detail)

st.divider()
st.caption(
    "Dataset: Kevin Hillstrom MineThatData randomized email marketing experiment. "
    "Model estimates are not guaranteed business outcomes; validate policy changes prospectively."
)
