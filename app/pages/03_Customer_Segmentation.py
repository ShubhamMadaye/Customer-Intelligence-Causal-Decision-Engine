import plotly.express as px
import streamlit as st

from utils import PALETTE, apply_custom_theme, get_config_and_data, style_plotly_fig
from src.analytics.segmentation import run_customer_segmentation

st.set_page_config(page_title="Customer Segmentation", layout="wide")
apply_custom_theme()
st.title("3. Customer Segmentation (RFM + PCA + K-Means)")

_, df = get_config_and_data()
k = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=8, value=4)

@st.cache_data(show_spinner="Running PCA & K-Means...")
def get_seg(n_clusters: int):
    return run_customer_segmentation(df, n_clusters=n_clusters, random_state=42)

res = get_seg(k)

c1, c2 = st.columns(2)
c1.metric("Silhouette Score", f"{res.silhouette:.4f}")
c2.metric("PCA 2D Variance Explained", f"{sum(res.pca_explained_variance_ratio):.2%}")

st.subheader("Cluster Profiles")
st.dataframe(res.cluster_profiles, width="stretch")

sample_df = res.df_segmented.sample(n=min(5000, len(res.df_segmented)), random_state=42)
fig = px.scatter(
    sample_df,
    x="pca_1",
    y="pca_2",
    color=sample_df["cluster_id"].astype(str),
    color_discrete_sequence=PALETTE,
    title="2D PCA Projection of Customer Segments (5,000 Sample)",
    opacity=0.65,
)
st.plotly_chart(style_plotly_fig(fig), width="stretch")
