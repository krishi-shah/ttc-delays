"""Overview: headline numbers, key findings and when delays happen."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from src.app.data import LINE_NAMES, findings, load

st.title("TTC subway delays: forecasts, causes and effects")
st.write(
    "How much delay will each subway line have next week, which hours are riskiest, and do "
    "home games and snowstorms actually cause delays? Every forecast here is tested against "
    "simple baselines, and every causal claim against placebo tests."
)

h = load("headline.json")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delay incidents", f"{h['total_incidents']:,}")
c2.metric("Delay minutes", f"{h['total_minutes']:,}")
c3.metric("Years covered", h["years_covered"])
c4.metric("Data through", h["last_date"])

st.header("What we found")
items = list(findings(load("key_results.json")).items())
for row in (items[:3], items[3:]):
    cols = st.columns(3)
    for col, (title, text) in zip(cols, row, strict=False):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)

st.header("When do delays happen?")
hm = load("hour_dow_heatmap.parquet")
c1, c2 = st.columns(2)
line = c1.radio(
    "Line", list(LINE_NAMES)[:3], format_func=LINE_NAMES.get, horizontal=True, key="heat_line"
)
measure = c2.radio("Measure", ["minutes", "incidents"], horizontal=True)
grid = hm[hm["line"] == line].pivot(index="dow", columns="hour", values=measure)
grid.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig = px.imshow(
    grid,
    color_continuous_scale="Blues",
    aspect="auto",
    labels=dict(x="Hour of day", y="", color=f"Delay {measure}"),
)
fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=330)
st.plotly_chart(fig, width="stretch")
st.caption(f"Total delay {measure} per weekday and hour, all years, {LINE_NAMES[line]}.")
