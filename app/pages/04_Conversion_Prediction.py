import plotly.express as px
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.models.propensity import train_and_evaluate_propensity_models
from src.preprocessing.pipeline import joint_stratified_split

st.set_page_config(page_title="Conversion Prediction", layout="wide")
apply_custom_theme()
st.title("4. Conversion Prediction (Calibrated Propensity Models)")

_, df = get_config_and_data()

@st.cache_resource(show_spinner="Training & calibrating propensity models...")
def get_propensity():
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)
    return train_and_evaluate_propensity_models(splits.train, splits.test, random_state=42)

res = get_propensity()
st.subheader("Model Comparison (Held-Out Test Set)")
st.dataframe(res.metrics_df, width="stretch")

fig = px.bar(
    res.metrics_df,
    x="model",
    y="roc_auc",
    color="model",
    color_discrete_sequence=PALETTE,
    title="ROC-AUC Comparison Across Calibrated Propensity Models",
    text_auto=".4f",
)
st.plotly_chart(style_plotly_fig(fig), width="stretch")
st.info("Note: Propensity models predict baseline conversion probability P(Y=1|X), not incremental treatment uplift.")
