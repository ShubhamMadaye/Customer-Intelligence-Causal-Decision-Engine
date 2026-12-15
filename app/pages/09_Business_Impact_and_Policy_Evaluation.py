import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    PALETTE, apply_custom_theme, dataframe_fingerprint, get_config_and_data,
    get_holdout_model_outputs, insight_card, page_header, section_heading,
    show_table, style_plotly_fig,
)
from src.evaluation.policy_evaluation import evaluate_targeting_policies_ipw

st.set_page_config(page_title="Business Impact & Policy Evaluation", page_icon="◈", layout="wide")
apply_custom_theme()
page_header(
    "Business Impact & Policy Evaluation",
    "Compare targeting strategies on the same held-out randomized population under a shared budget.",
    "09 · EXPERIMENTAL POLICY EVALUATION",
)

_, df = get_config_and_data()
with st.sidebar:
    st.header("Evaluation assumptions")
    budget = st.slider("Test-set budget ($)", 50.0, 500.0, 200.0, 50.0)
    unit_cost = st.slider("Email cost per customer ($)", 0.01, 0.20, 0.05, 0.01)
    gross_margin = st.slider("Gross margin (%)", 10, 70, 40, 5) / 100

fingerprint = dataframe_fingerprint(df)
test_df, uplift_m, uplift_w, propensity = get_holdout_model_outputs(fingerprint, df)
policy_df = evaluate_targeting_policies_ipw(
    test_df=test_df,
    uplift_mens=uplift_m,
    uplift_womens=uplift_w,
    propensity_scores=propensity,
    budget=budget,
    unit_cost=unit_cost,
    gross_margin=gross_margin,
    n_bootstrap=200,
)

section_heading(
    "Out-of-sample policy comparison",
    f"Held-out randomized test population: {len(test_df):,} customers. Estimates are evaluated using inverse propensity weighting (IPW).",
)
if not {"strategy", "inc_profit"}.issubset(policy_df.columns):
    st.error("The policy evaluator output is missing required columns: strategy and inc_profit.")
    st.stop()

show_table(policy_df)

fig = go.Figure()
colors = {"Random Targeting": PALETTE[5], "Propensity Targeting": PALETTE[2], "Causal Uplift Targeting": PALETTE[0]}
for _, row in policy_df.iterrows():
    has_ci = {"profit_ci_95_low", "profit_ci_95_high"}.issubset(policy_df.columns)
    error_y = None
    if has_ci:
        error_y = dict(
            type="data", symmetric=False,
            array=[max(0.0, float(row["profit_ci_95_high"] - row["inc_profit"]))],
            arrayminus=[max(0.0, float(row["inc_profit"] - row["profit_ci_95_low"]))],
        )
    fig.add_trace(go.Bar(
        x=[row["strategy"]], y=[row["inc_profit"]], name=row["strategy"],
        marker_color=colors.get(row["strategy"], PALETTE[0]), error_y=error_y,
        hovertemplate="%{x}<br>Incremental profit: $%{y:,.2f}<extra></extra>",
    ))
fig.update_layout(
    title="Estimated incremental profit by targeting policy",
    yaxis_title="Incremental profit ($)", xaxis_title="", showlegend=False,
)
st.plotly_chart(style_plotly_fig(fig), width="stretch")

if {"strategy", "inc_profit", "profit_ci_95_low", "profit_ci_95_high"}.issubset(policy_df.columns):
    uplift = policy_df.loc[policy_df["strategy"].eq("Causal Uplift Targeting")]
    prop = policy_df.loc[policy_df["strategy"].eq("Propensity Targeting")]
    if not uplift.empty and not prop.empty:
        delta = float(uplift.iloc[0]["inc_profit"] - prop.iloc[0]["inc_profit"])
        insight_card(
            "How to interpret this comparison",
            f"The uplift policy's estimated incremental profit differs from propensity targeting by ${delta:+,.2f}. "
            "Use the bootstrap intervals to assess uncertainty; a positive point estimate alone does not establish a statistically reliable policy improvement.",
            "#0F766E" if delta > 0 else "#D97706",
        )

st.divider()
section_heading(
    "Estimated customer response heterogeneity",
    "Baseline purchase propensity and estimated treatment uplift answer different questions. Customer-level causal types are latent, not directly observed.",
)
quad_df = test_df[["segment"]].copy()
quad_df["baseline_propensity"] = np.asarray(propensity)
quad_df["estimated_mens_uplift"] = np.asarray(uplift_m)
# Plot a deterministic sample to keep the page responsive without changing model outputs.
quad_df = quad_df.sample(n=min(3500, len(quad_df)), random_state=42)
fig_q = px.scatter(
    quad_df,
    x="baseline_propensity", y="estimated_mens_uplift", color="segment",
    color_discrete_sequence=PALETTE, opacity=0.55,
    labels={"baseline_propensity": "Predicted baseline conversion propensity", "estimated_mens_uplift": "Estimated Mens email uplift", "segment": "Randomized arm"},
    title="Purchase propensity versus estimated treatment uplift",
)
fig_q.add_hline(y=0.0, line_dash="dash", line_color="#98A2B3")
st.plotly_chart(style_plotly_fig(fig_q), width="stretch")

with st.expander("Statistical interpretation and limitations"):
    st.markdown(
        """
        - High propensity does not imply high treatment uplift. A customer may purchase without receiving an email.
        - Near-zero uplift alone cannot distinguish Sure Things from Lost Causes; baseline propensity is needed for an estimated quadrant interpretation.
        - The model estimates conditional treatment effects. It cannot reveal both potential outcomes for an individual customer.
        - IPW estimates depend on correct treatment assignment probabilities and the policy evaluation implementation.
        - Results describe short-term outcomes in the Hillstrom randomized experiment; they do not establish long-term customer value or guaranteed future profit.
        """
    )
