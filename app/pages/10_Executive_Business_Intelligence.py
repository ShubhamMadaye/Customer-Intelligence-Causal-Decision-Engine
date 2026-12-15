"""Executive-facing view of measured policy evidence and model-based opportunities."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    PALETTE, apply_custom_theme, dataframe_fingerprint, get_config_and_data,
    get_holdout_model_outputs, insight_card, page_header, section_heading,
    show_table, style_plotly_fig,
)
from src.analytics.business_intelligence import run_business_diagnosis
from src.evaluation.policy_evaluation import evaluate_targeting_policies_ipw
from src.optimisation.budget_allocator import optimize_campaign_allocation

st.set_page_config(page_title="Executive Intelligence | Customer Decision Engine", page_icon="◈", layout="wide")
apply_custom_theme()

with st.sidebar:
    st.markdown("<div style='font-size:1.05rem;font-weight:750;color:#f3f4f5;padding:.35rem 0 1rem'>◈ &nbsp; CUSTOMER INTELLIGENCE</div>", unsafe_allow_html=True)
    st.caption("DECISION WORKSPACE")
    st.markdown("**Executive overview**")
    st.caption("Policy evidence · Opportunities · Actions")
    st.divider()
    st.markdown("**Planning assumptions**")
    st.caption("Used only for the what-if projection below.")

config, df = get_config_and_data()
with st.sidebar:
    sim_budget = st.slider("Campaign budget ($)", 50.0, 600.0, 250.0, 25.0)
    sim_target_pct = st.slider("Maximum audience share", 10, 100, 50, 5, format="%d%%")
    sim_campaign = st.selectbox("Campaign policy", ["Optimal arm (Mens / Womens)", "Mens E-Mail only", "Womens E-Mail only"])
    sim_channels = st.multiselect(
        "Eligible channels", options=sorted(df["channel"].dropna().unique().tolist()),
        default=sorted(df["channel"].dropna().unique().tolist()),
    )
    sim_cost = st.slider("Email cost per customer ($)", 0.01, 0.20, 0.05, 0.01)
    gross_margin = st.slider("Gross margin", 10, 70, 40, 5, format="%d%%") / 100

page_header(
    "Dashboard",
    "A concise view of campaign economics, customer opportunities and evidence-backed decisions.",
    "CUSTOMER INTELLIGENCE  /  EXECUTIVE VIEW",
)

with st.spinner("Preparing held-out predictions and policy evaluation..."):
    fingerprint = dataframe_fingerprint(df)
    test_df, uplift_m, uplift_w, propensity = get_holdout_model_outputs(fingerprint, df)
    policy_df = evaluate_targeting_policies_ipw(
        test_df=test_df, uplift_mens=uplift_m, uplift_womens=uplift_w,
        propensity_scores=propensity, budget=sim_budget, unit_cost=sim_cost,
        gross_margin=gross_margin, n_bootstrap=150,
    )
    diagnosis = run_business_diagnosis(
        test_df, uplift_m, uplift_w, propensity, policy_df,
        unit_cost=sim_cost, gross_margin=gross_margin,
    )

required_cols = {"strategy", "inc_profit", "romi_pct"}
if not required_cols.issubset(policy_df.columns):
    st.error(f"Policy evaluator returned an unexpected schema. Missing: {sorted(required_cols - set(policy_df.columns))}")
    st.stop()

uplift_rows = policy_df[policy_df["strategy"].eq("Causal Uplift Targeting")]
prop_rows = policy_df[policy_df["strategy"].eq("Propensity Targeting")]
if uplift_rows.empty or prop_rows.empty:
    st.warning("Expected uplift and propensity policies were not both returned. Review the evaluator output.")
    show_table(policy_df)
    st.stop()

uplift_row, propensity_row = uplift_rows.iloc[0], prop_rows.iloc[0]
profit_delta = float(uplift_row["inc_profit"] - propensity_row["inc_profit"])
romi = float(uplift_row["romi_pct"])

# Three primary KPIs, matching the reference layout while using only real project metrics.
k1, k2, k3 = st.columns(3, gap="medium")
k1.metric("Uplift policy · incremental profit", f"${float(uplift_row['inc_profit']):,.2f}")
k2.metric("Profit vs propensity policy", f"${profit_delta:+,.2f}", delta="Uplift minus propensity")
k3.metric("Uplift policy · ROMI", f"{romi:.1f}%")
st.caption(f"Held-out randomized test population: {len(test_df):,} customers  ·  IPW policy estimates  ·  Current budget: ${sim_budget:,.0f}")

# Hero chart: equivalent visual role to the reference's revenue-over-time panel.
section_heading("Policy performance", "Estimated incremental profit under the same held-out population and budget assumptions.")
chart_df = policy_df.copy()
chart_df["inc_profit"] = pd.to_numeric(chart_df["inc_profit"], errors="coerce")
chart_df = chart_df.dropna(subset=["inc_profit"])
fig = px.bar(
    chart_df, x="strategy", y="inc_profit", color="strategy",
    color_discrete_sequence=["#19B98A", "#8B8F98", "#D9D9D9"],
    text=chart_df["inc_profit"].map(lambda value: f"${value:,.0f}"),
    labels={"strategy": "Targeting policy", "inc_profit": "Estimated incremental profit ($)"},
)
fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
fig.update_layout(showlegend=False, height=330, bargap=.48, yaxis_title="Incremental profit ($)", xaxis_title=None)
# Add a zero reference so negative policy value is immediately visible.
fig.add_hline(y=0, line_width=1, line_color="#60666d", opacity=.8)
st.plotly_chart(style_plotly_fig(fig), width="stretch", config={"displayModeBar": False})

if profit_delta > 0:
    insight_card(
        "Decision signal · uplift policy leads",
        f"Under the current assumptions, causal uplift targeting has ${profit_delta:,.2f} higher estimated incremental profit than propensity targeting. Check the bootstrap interval and validate prospectively before changing live campaign policy.",
    )
elif profit_delta < 0:
    insight_card(
        "Decision signal · propensity policy leads",
        f"Under the current assumptions, propensity targeting has ${abs(profit_delta):,.2f} higher estimated incremental profit. This is useful evidence that uplift targeting is not guaranteed to outperform every baseline in every configuration.",
        "#D9A15B",
    )
else:
    insight_card("Decision signal · no estimated difference", "The two policies have equal estimated incremental profit under the current assumptions.")

# Two lower dashboard panels, echoing the reference's paired cards.
left, right = st.columns([1.05, 1.35], gap="medium")
with left:
    with st.container(border=True):
        section_heading("Customer opportunities", "Estimated cohorts from baseline propensity and treatment-effect predictions.")
        opp = diagnosis.opportunity_summary.copy()
        if not opp.empty:
            show_table(opp, height=245)
            if {"opportunity_type", "n_customers"}.issubset(opp.columns):
                top = opp.sort_values("n_customers", ascending=False).iloc[0]
                st.caption(f"Largest estimated cohort: {top['opportunity_type']} · {int(top['n_customers']):,} customers")
        else:
            st.info("No opportunity cohorts were returned for this evaluation.")
with right:
    with st.container(border=True):
        section_heading("Treatment-effect by segment", "Where estimated response differs across observed customer attributes.")
        seg = diagnosis.segment_performance.copy()
        needed = {"channel", "mean_uplift_mens", "prior_affinity"}
        if not seg.empty and needed.issubset(seg.columns):
            seg_fig = px.bar(
                seg, x="channel", y="mean_uplift_mens", color="prior_affinity", barmode="group",
                color_discrete_sequence=["#19B98A", "#858B92", "#D9D9D9"],
                labels={"channel": "Channel", "mean_uplift_mens": "Mean estimated uplift", "prior_affinity": "Prior affinity"},
            )
            seg_fig.update_layout(height=245, margin=dict(l=25, r=12, t=15, b=35), legend_title=None)
            st.plotly_chart(style_plotly_fig(seg_fig), width="stretch", config={"displayModeBar": False})
        else:
            st.info("Segment performance is unavailable or does not contain the expected fields.")

st.divider()
section_heading("What-if campaign planner", "Scenario projections from the trained uplift models. These are not experimentally observed outcomes.")
eligible = test_df["channel"].isin(sim_channels).to_numpy()
if not eligible.any():
    st.warning("Select at least one eligible channel in the sidebar to run the simulator.")
else:
    um = np.asarray(uplift_m)[eligible].copy()
    uw = np.asarray(uplift_w)[eligible].copy()
    if sim_campaign == "Mens E-Mail only":
        uw[:] = -1.0
    elif sim_campaign == "Womens E-Mail only":
        um[:] = -1.0
    eligible_cap_cost = int(eligible.sum() * sim_target_pct / 100) * sim_cost
    effective_budget = min(sim_budget, eligible_cap_cost)
    sim = optimize_campaign_allocation(um, uw, unit_cost=sim_cost, gross_margin=gross_margin, budget=effective_budget)
    sim_romi = (sim.expected_incremental_profit / sim.total_cost * 100) if sim.total_cost > 0 else 0.0
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Customers selected", f"{sim.n_targeted:,}")
    s2.metric("Expected incremental conversions", f"{sim.expected_incremental_conversions:.1f}")
    s3.metric("Expected incremental revenue", f"${sim.expected_incremental_revenue:,.2f}")
    s4.metric("Expected incremental profit", f"${sim.expected_incremental_profit:,.2f}")
    st.caption(f"Eligible audience: {int(eligible.sum()):,} · Effective budget after audience cap: ${effective_budget:,.2f} · Projected ROMI: {sim_romi:.1f}%")

st.divider()
section_heading("Recommended business actions", "Prioritized signals from the diagnosis engine. Treat recommendations as hypotheses to validate, not automatic instructions.")
actions = diagnosis.action_plan.copy()
if actions.empty:
    st.info("No action recommendations were returned for the current evaluation. Review diagnosis inputs and recommendation rules.")
else:
    show_table(actions)

with st.expander("Policy details, assumptions & limitations"):
    show_table(policy_df)
    st.markdown(
        """
        - **IPW policy results** estimate policy value using the randomized held-out test set.
        - **What-if planner** results are model-based projections under user-selected assumptions.
        - Customer categories such as Sure Things and Persuadables are latent estimates, not directly observed labels.
        - A higher point estimate alone does not establish a reliable improvement; inspect uncertainty intervals and validate with a prospective randomized campaign.
        - Hillstrom measures short-term email response. It does not establish long-term retention, customer lifetime value or total company profitability.
        """
    )
