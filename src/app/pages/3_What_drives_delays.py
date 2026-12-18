"""SHAP feature importance and the top causes of delay minutes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import plotly.express as px
import streamlit as st

from src.app.data import LINE_COLORS, LINE_NAMES, image, load
from src.app.ui import chart, page_header

page_header(
    "What drives delays",
    "Which inputs the forecast leans on, and which recorded causes add up to the most lost "
    "minutes on each line.",
    eyebrow="Explore",
)

st.header("What the forecast model relies on")
st.image(image("shap_summary.png"), width=760)
st.caption(
    "SHAP values for the LightGBM forecaster, most important feature first. Each dot is one "
    "hour; its position is how much that feature pushed the forecast up or down, and its "
    "colour is the feature's value (red high, blue low)."
)

st.header("Top causes")
tc = load("top_causes.parquet")
opts = [ln for ln in LINE_NAMES if ln in set(tc["line"])]
line = st.segmented_control("Line", opts, format_func=LINE_NAMES.get, default=opts[0]) or opts[0]
t = tc[tc["line"] == line].sort_values("minutes")
fig = px.bar(
    t,
    x="minutes",
    y="cause",
    orientation="h",
    hover_data=["incidents"],
    color_discrete_sequence=[LINE_COLORS[line]],
)
fig.update_traces(marker_line_width=0, hovertemplate="%{y}: %{x:,} minutes<extra></extra>")
chart(
    fig,
    height=520,
    xaxis_title="Delay minutes since 2019",
    yaxis_title="",
    bargap=0.35,
    margin=dict(t=16),
    xaxis=dict(showgrid=True),
    yaxis=dict(showgrid=False),
)
