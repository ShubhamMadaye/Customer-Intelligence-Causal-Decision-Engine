"""Shared dark executive UI and data-loading utilities for the Streamlit application."""
from pathlib import Path
import sys
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ingestion import load_config, load_raw_data  # noqa: E402

PALETTE = ["#D9D9D9", "#19B98A", "#8B8F98", "#E2A65A", "#8E83D8", "#5E9BCB"]


def apply_custom_theme() -> None:
    """Apply a dark, low-contrast executive dashboard theme inspired by the reference."""
    st.markdown(
        """
        <style>
        :root {
          --canvas:#0b0c0e; --sidebar:#08090a; --surface:#151719;
          --surface-2:#1b1e21; --line:#292d31; --ink:#f2f3f4;
          --muted:#969ba2; --accent:#19b98a; --danger:#e45d68;
        }
        html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        .stApp { background:var(--canvas); color:var(--ink); }
        [data-testid="stHeader"] { background:rgba(11,12,14,.96); }
        [data-testid="stToolbar"] { right:1rem; }
        [data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid #17191b; }
        [data-testid="stSidebar"] > div:first-child { background:var(--sidebar); }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label { color:#aeb2b8; }
        [data-testid="stSidebarNav"] { padding-top:.4rem; }
        [data-testid="stSidebarNav"] a { border-radius:10px; margin:2px 8px; color:#aeb2b8; }
        [data-testid="stSidebarNav"] a:hover { background:#191c1f; color:#fff; }
        [data-testid="stSidebarNav"] a[aria-current="page"] { background:#202326; color:#fff; }
        .block-container { padding-top:1.55rem; padding-bottom:2.5rem; max-width:1600px; }
        h1,h2,h3,h4 { color:var(--ink)!important; letter-spacing:-.025em; }
        h1 { font-size:1.8rem!important; font-weight:680!important; }
        h2 { font-size:1.25rem!important; font-weight:650!important; margin-top:1.2rem!important; }
        h3 { font-size:1rem!important; font-weight:620!important; }
        p, li, label, [data-testid="stMarkdownContainer"] { color:#c5c8cc; }
        [data-testid="stCaptionContainer"] p, .small-note { color:var(--muted)!important; }
        [data-testid="stMetric"] { background:var(--surface); border:1px solid #1d2023; border-radius:14px; padding:17px 19px; min-height:112px; }
        [data-testid="stMetricLabel"] { color:#a4a9af!important; font-size:.82rem; font-weight:520; }
        [data-testid="stMetricValue"] { color:#f5f6f7!important; font-size:1.75rem; font-weight:720; }
        [data-testid="stMetricDelta"] { font-size:.78rem; }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:11px; overflow:hidden; }
        [data-testid="stTable"] { background:var(--surface); }
        div[data-testid="stPlotlyChart"] { background:var(--surface); border:1px solid #1d2023; border-radius:14px; padding:8px 8px 2px; }
        [data-testid="stVerticalBlockBorderWrapper"] { background:var(--surface); border:1px solid #24282c; border-radius:14px; }
        [data-testid="stExpander"] { border:1px solid var(--line); border-radius:11px; background:#111315; }
        [data-testid="stAlert"] { border-radius:11px; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div { background:#171a1d; border-color:#34393e; }
        [data-testid="stSlider"] [data-baseweb="slider"] { padding-top:.4rem; }
        hr { border-color:#25292d!important; }
        .page-eyebrow { color:var(--accent); text-transform:uppercase; letter-spacing:.12em; font-size:.68rem; font-weight:750; margin-bottom:.35rem; }
        .page-subtitle { color:var(--muted); font-size:.94rem; margin-top:-.35rem; margin-bottom:1.25rem; line-height:1.5; }
        .insight-card { background:linear-gradient(110deg,#171b1d,#141618); border:1px solid #282d30; border-left:3px solid var(--accent); border-radius:12px; padding:14px 17px; margin:6px 0 12px; }
        .insight-card .kicker { color:#a6abb1; font-size:.68rem; text-transform:uppercase; letter-spacing:.1em; font-weight:720; }
        .insight-card .body { color:#e4e6e8; font-size:.91rem; margin-top:5px; line-height:1.55; }
        .section-kicker { color:#a3a8ae; font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; font-weight:700; }
        .muted-divider { height:1px; background:#24282c; margin:1.1rem 0; }
        button[kind="primary"] { border-radius:9px; background:#168f6d; border-color:#168f6d; }
        button[kind="secondary"] { border-radius:9px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str = "CUSTOMER INTELLIGENCE") -> None:
    st.markdown(f'<div class="page-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def section_heading(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def insight_card(title: str, message: str, accent: str = "#19B98A") -> None:
    st.markdown(
        f'<div class="insight-card" style="border-left-color:{accent}">'
        f'<div class="kicker">{title}</div><div class="body">{message}</div></div>',
        unsafe_allow_html=True,
    )


def show_table(data: Any, *, height: int | None = None, hide_index: bool = True) -> None:
    kwargs: dict[str, Any] = {"width": "stretch", "hide_index": hide_index}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(data, **kwargs)


def style_plotly_fig(fig):
    """Apply a consistent dark analytical style to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color="#c5c8cc", size=11),
        title=dict(font=dict(size=14, color="#e9ebed"), x=0.02, xanchor="left"),
        margin=dict(l=38, r=20, t=48, b=38),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
        hoverlabel=dict(bgcolor="#202428", font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#34393e", tickfont=dict(color="#aeb3b9"))
    fig.update_yaxes(showgrid=True, gridcolor="#252a2e", zeroline=False, linecolor="#34393e", tickfont=dict(color="#aeb3b9"))
    return fig


@st.cache_data(show_spinner=False)
def get_config_and_data():
    config = load_config(ROOT / "configs" / "config.yaml")
    df = load_raw_data(ROOT / config["paths"]["raw_data"])
    return config, df


@st.cache_resource(show_spinner="Preparing shared propensity and uplift models...")
def get_holdout_model_outputs(data_fingerprint: str, _df):
    """Train once per dataset fingerprint and return predictions for the fixed test split."""
    from src.causal.meta_learners import XLearner
    from src.models.propensity import train_and_evaluate_propensity_models
    from src.preprocessing.pipeline import joint_stratified_split

    splits = joint_stratified_split(_df, test_size=0.2, val_size=0.2, random_state=42)
    df_m = splits.train[splits.train["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_m["w"] = (df_m["segment"] == "Mens E-Mail").astype(int)
    df_w = splits.train[splits.train["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
    df_w["w"] = (df_w["segment"] == "Womens E-Mail").astype(int)

    uplift_m = XLearner(random_state=42).fit(df_m, "w", "conversion").predict_uplift(splits.test)
    uplift_w = XLearner(random_state=42).fit(df_w, "w", "conversion").predict_uplift(splits.test)
    propensity = train_and_evaluate_propensity_models(
        splits.train, splits.test, random_state=42
    ).test_predictions["LightGBM"]
    return splits.test, uplift_m, uplift_w, propensity


def dataframe_fingerprint(df) -> str:
    """Stable content fingerprint for cache invalidation."""
    import hashlib
    import pandas as pd

    values = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(values).hexdigest()
