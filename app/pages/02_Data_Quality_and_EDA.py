import plotly.express as px
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.analytics.stats import check_covariate_balance
from src.data.validation import validate_hillstrom_dataframe

st.set_page_config(page_title="Data Quality & EDA", layout="wide")
apply_custom_theme()
st.title("2. Data Quality & Exploratory Data Analysis")

config, df = get_config_and_data()
report = validate_hillstrom_dataframe(df, config)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Validation Status", "PASSED" if report.passed else "FAILED")
c2.metric("Missing Values", sum(report.missing_counts.values()))
c3.metric("Funnel Mismatches", report.funnel_mismatches)
c4.metric("Conversions w/o Visit", report.conversions_without_visit)

st.subheader("Randomized Covariate Balance Check")
balance_df = check_covariate_balance(df)
st.dataframe(balance_df, width="stretch")

st.subheader("Interactive Outcome Exploration")
channel_filter = st.multiselect("Filter by Channel", options=df["channel"].unique(), default=list(df["channel"].unique()))
df_filt = df[df["channel"].isin(channel_filter)]

fig = px.histogram(
    df_filt[df_filt["conversion"] == 1],
    x="spend",
    color="segment",
    color_discrete_sequence=PALETTE,
    nbins=30,
    barmode="overlay",
    title="Spend Distribution Among Converting Customers",
)
st.plotly_chart(style_plotly_fig(fig), width="stretch")
