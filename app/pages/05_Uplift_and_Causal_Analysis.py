import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.causal.meta_learners import SLearner, TLearner, XLearner
from src.evaluation.uplift_metrics import compute_decile_uplift, compute_uplift_and_qini_curves
from src.preprocessing.pipeline import joint_stratified_split

st.set_page_config(page_title="Uplift & Causal Analysis", layout="wide")
apply_custom_theme()
st.title("5. Uplift & Causal Analysis (S, T, and X-Learners)")

_, df = get_config_and_data()
arm_choice = st.sidebar.selectbox("Treatment Arm vs Control", ["Mens E-Mail", "Womens E-Mail"])

@st.cache_resource(show_spinner="Fitting S, T, and X-Learners...")
def get_uplift_results(arm: str):
    df_bin = df[df["segment"].isin([arm, "No E-Mail"])].copy()
    df_bin["w"] = (df_bin["segment"] == arm).astype(int)
    splits = joint_stratified_split(df_bin, test_size=0.2, val_size=0.2, random_state=42)

    learners = {
        "S-Learner": SLearner(random_state=42),
        "T-Learner": TLearner(random_state=42),
        "X-Learner": XLearner(random_state=42),
    }
    curves = {}
    metrics = []
    preds_map = {}
    for name, model in learners.items():
        model.fit(splits.train, treatment_col="w", target_col="conversion")
        preds = model.predict_uplift(splits.test)
        preds_map[name] = preds
        res = compute_uplift_and_qini_curves(splits.test["conversion"].values, splits.test["w"].values, preds)
        curves[name] = res.curve_df
        metrics.append({"model": name, "AUUC": res.auuc, "Qini_Coefficient": res.qini_coefficient})

    return splits.test, curves, metrics, preds_map

test_df, curves, metrics, preds_map = get_uplift_results(arm_choice)
st.dataframe(metrics, width="stretch")

fig = go.Figure()
for idx, (name, cdf) in enumerate(curves.items()):
    fig.add_trace(go.Scatter(x=cdf["fraction"], y=cdf["qini"], mode="lines", name=name, line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5)))
first_cdf = next(iter(curves.values()))
fig.add_trace(go.Scatter(x=first_cdf["fraction"], y=first_cdf["random_qini"], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#64748B")))
fig.update_layout(title=f"Qini Curves ({arm_choice} vs No E-Mail)", xaxis_title="Fraction of Population Targeted", yaxis_title="Cumulative Incremental Conversions")
st.plotly_chart(style_plotly_fig(fig), width="stretch")

decile_df = compute_decile_uplift(test_df["conversion"].values, test_df["w"].values, preds_map["X-Learner"])
fig_dec = px.bar(decile_df, x="decile", y="observed_lift", color_discrete_sequence=[PALETTE[0]], title="X-Learner Empirical Lift by Predicted Uplift Decile")
st.plotly_chart(style_plotly_fig(fig_dec), width="stretch")
