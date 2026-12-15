import plotly.express as px
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.analytics.stats import compute_treatment_effects

st.set_page_config(page_title="Executive Overview", layout="wide")
apply_custom_theme()
st.title("1. Executive Overview")

_, df = get_config_and_data()
effects_df = compute_treatment_effects(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{len(df):,}")
c2.metric("Overall Conversion Rate", f"{df['conversion'].mean():.3%}")
c3.metric("Total Observed Revenue", f"${df['spend'].sum():,.2f}")
c4.metric("Avg Order Value (Converters)", f"${df.loc[df['conversion'] == 1, 'spend'].mean():.2f}")

st.subheader("Experimental Arm Performance")
arm_summary = (
    df.groupby("segment", as_index=False)
    .agg(
        customers=("recency", "count"),
        visit_rate=("visit", "mean"),
        conversion_rate=("conversion", "mean"),
        mean_spend=("spend", "mean"),
        total_revenue=("spend", "sum"),
    )
)
st.dataframe(arm_summary, width="stretch")

fig = px.bar(
    arm_summary,
    x="segment",
    y="conversion_rate",
    color="segment",
    color_discrete_sequence=PALETTE,
    title="Conversion Rate by Experimental Arm",
    text_auto=".3%",
)
st.plotly_chart(style_plotly_fig(fig), width="stretch")

st.subheader("Pairwise Average Treatment Effects (FDR-Corrected)")
st.dataframe(effects_df, width="stretch")
