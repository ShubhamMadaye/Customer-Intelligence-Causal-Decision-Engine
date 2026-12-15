import plotly.express as px
import streamlit as st

from utils import apply_custom_theme, get_config_and_data, style_plotly_fig
from src.causal.meta_learners import XLearner
from src.models.propensity import train_and_evaluate_propensity_models
from src.optimisation.budget_allocator import (
    compare_targeting_strategies,
    optimize_campaign_allocation,
    run_sensitivity_analysis,
)
from src.preprocessing.pipeline import joint_stratified_split

st.set_page_config(page_title="Campaign Optimisation", layout="wide")
apply_custom_theme()
st.title("6. Marketing Campaign Optimisation")

_, df = get_config_and_data()
budget = st.sidebar.slider("Campaign Budget ($)", min_value=50.0, max_value=1000.0, value=300.0, step=50.0)
unit_cost = st.sidebar.slider("Email Unit Cost ($)", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
gross_margin = st.sidebar.slider("Gross Margin", min_value=0.10, max_value=0.70, value=0.40, step=0.05)

@st.cache_resource(show_spinner="Computing uplift & propensity scores...")
def get_scores():
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)
    df_m = splits.train[splits.train["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_m["w"] = (df_m["segment"] == "Mens E-Mail").astype(int)
    df_w = splits.train[splits.train["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
    df_w["w"] = (df_w["segment"] == "Womens E-Mail").astype(int)

    xm = XLearner(random_state=42).fit(df_m, "w", "conversion").predict_uplift(splits.test)
    xw = XLearner(random_state=42).fit(df_w, "w", "conversion").predict_uplift(splits.test)
    prop = train_and_evaluate_propensity_models(splits.train, splits.test, random_state=42).test_predictions["LightGBM"]
    return xm, xw, prop

uplift_m, uplift_w, prop_scores = get_scores()

opt_res = optimize_campaign_allocation(uplift_m, uplift_w, unit_cost=unit_cost, gross_margin=gross_margin, budget=budget)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers Targeted", f"{opt_res.n_targeted:,}")
c2.metric("Budget Utilization", f"{opt_res.budget_utilization:.1%}")
c3.metric("Expected Inc. Revenue", f"${opt_res.expected_incremental_revenue:,.2f}")
c4.metric("Expected Inc. Profit", f"${opt_res.expected_incremental_profit:,.2f}")

st.subheader("Strategy Comparison Under Identical Budget")
comp_df = compare_targeting_strategies(uplift_m, prop_scores, unit_cost=unit_cost, gross_margin=gross_margin, budget=budget)
st.dataframe(comp_df, width="stretch")

st.subheader("Profit Sensitivity Analysis (Unit Cost x Gross Margin)")
sens_df = run_sensitivity_analysis(uplift_m, uplift_w, budget=budget)
fig = px.density_heatmap(sens_df, x="unit_cost", y="gross_margin", z="expected_inc_profit", text_auto=".2f", color_continuous_scale="Blues", title="Expected Incremental Profit ($)")
st.plotly_chart(style_plotly_fig(fig), width="stretch")
