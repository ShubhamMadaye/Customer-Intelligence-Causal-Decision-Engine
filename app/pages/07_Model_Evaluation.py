import plotly.express as px
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.analytics.explainability import compute_tree_shap, explain_local_customer
from src.causal.meta_learners import TLearner
from src.preprocessing.pipeline import PRE_TREATMENT_COLS, joint_stratified_split

st.set_page_config(page_title="Model Evaluation & Explainability", layout="wide")
apply_custom_theme()
st.title("7. Model Evaluation & TreeSHAP Explainability")

_, df = get_config_and_data()

@st.cache_resource(show_spinner="Computing TreeSHAP explanations...")
def get_shap():
    df_bin = df[df["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_bin["w"] = (df_bin["segment"] == "Mens E-Mail").astype(int)
    splits = joint_stratified_split(df_bin, test_size=0.2, val_size=0.2, random_state=42)
    t_learner = TLearner(random_state=42).fit(splits.train, "w", "conversion")
    X_sample = t_learner.preprocessor.transform(splits.test[PRE_TREATMENT_COLS].head(500))
    feat_names = list(t_learner.preprocessor.get_feature_names_out())
    return compute_tree_shap(t_learner.mu_1, X_sample, feat_names), feat_names

shap_res, feat_names = get_shap()

fig = px.bar(
    shap_res.global_importance.head(10),
    x="mean_abs_shap",
    y="feature",
    orientation="h",
    color_discrete_sequence=[PALETTE[0]],
    title="Global Feature Importance (Mean |SHAP| on Treated Outcome Model)",
)
fig.update_layout(yaxis={"categoryorder": "total ascending"})
st.plotly_chart(style_plotly_fig(fig), width="stretch")

row_idx = st.number_input("Inspect Local Customer Index (0-499)", min_value=0, max_value=499, value=0)
local_df = explain_local_customer(shap_res.shap_values, feat_names, int(row_idx))
st.dataframe(local_df, width="stretch")
st.caption("Governance Note: SHAP values explain predictive model attributions, not causal treatment effects.")
