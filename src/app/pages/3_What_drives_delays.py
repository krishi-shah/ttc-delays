"""SHAP feature importance and the top causes of delay minutes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import plotly.express as px
import streamlit as st

from src.app.data import LINE_COLORS, LINE_NAMES, image, load

st.title("What drives delays")

st.header("What the forecast model relies on")
st.image(image("shap_summary.png"), width=760)
st.caption(
    "SHAP values for the LightGBM forecaster, most important feature first. Each dot is one "
    "hour; its position is how much that feature pushed the forecast up or down, and its "
    "colour is the feature's value (red high, blue low)."
)

st.header("Top causes")
tc = load("top_causes.parquet")
line = st.radio(
    "Line",
    [ln for ln in LINE_NAMES if ln in set(tc["line"])],
    format_func=LINE_NAMES.get,
    horizontal=True,
)
t = tc[tc["line"] == line].sort_values("minutes")
fig = px.bar(
    t,
    x="minutes",
    y="cause",
    orientation="h",
    hover_data=["incidents"],
    color_discrete_sequence=[LINE_COLORS[line]],
)
fig.update_layout(
    xaxis_title="Delay minutes since 2019",
    yaxis_title="",
    margin=dict(l=10, r=10, t=10, b=10),
    height=520,
)
st.plotly_chart(fig, use_container_width=True)
