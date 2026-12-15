import streamlit as st
from utils import apply_custom_theme, page_header, insight_card

st.set_page_config(page_title="Technical Methodology", page_icon="◈", layout="wide")
apply_custom_theme()
page_header(
    "Technical Methodology & Causal Governance",
    "The statistical framework, data controls and assumptions behind the decision engine.",
    "08 · METHODS & GOVERNANCE",
)

insight_card(
    "Core distinction",
    "Propensity estimates who is likely to purchase. Uplift estimates how expected outcomes change under a treatment versus a control. These quantities should not be interpreted interchangeably.",
)

with st.container(border=True):
    st.subheader("1. Neyman–Rubin potential outcomes framework")
    st.markdown(
        "For customer *i*, only one potential outcome is observed: "
        "$Y_i = Y_i(W_i)$. The objective is to estimate conditional treatment effects:"
    )
    st.latex(r"\tau(X) = \mathbb{E}[Y(1)-Y(0)\mid X]")
    st.caption("For the multi-arm experiment, treatment contrasts are defined relative to the selected control arm.")

with st.container(border=True):
    st.subheader("2. Data leakage firewall")
    st.markdown(
        """
        - **Post-treatment variable quarantine:** `visit` is a post-treatment intermediate variable and is excluded from pre-treatment model features.
        - **Joint stratified splitting:** train, validation and test partitions preserve treatment-arm and conversion balance.
        - **Train-only preprocessing:** scalers, encoders and feature transformations are fitted on training data, then applied to held-out partitions.
        - **Held-out policy evaluation:** policy comparisons are performed on data not used to fit the corresponding models.
        """
    )

with st.container(border=True):
    st.subheader("3. Interpretation and limitations")
    st.markdown(
        """
        - The dataset captures short-term response to email campaigns, not multi-year customer lifetime value.
        - Conversion is a rare outcome, so metrics must be interpreted with class imbalance in mind.
        - Individual treatment effects are estimated; the two potential outcomes for the same customer cannot both be observed.
        - Feature attribution explains model predictions and does not establish causal mechanisms.
        - Policy estimates depend on the validity of the randomization, evaluation weights and business assumptions such as unit cost and gross margin.
        """
    )
