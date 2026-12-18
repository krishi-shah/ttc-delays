"""Overview: headline numbers, key findings and when delays happen."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from src.app.data import LINE_NAMES, findings, load, verdicts
from src.app.ui import chart, page_header

h = load("headline.json")
page_header(
    "TTC subway delays",
    "How much delay will each subway line have next week, which hours are riskiest, and do "
    "home games and snowstorms actually cause delays? Every forecast is tested against simple "
    "baselines, and every causal claim against placebo tests.",
    eyebrow="Toronto · forecasting, causal effects and anomalies",
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Delay incidents", f"{h['total_incidents']:,}", border=True)
c2.metric("Delay minutes", f"{h['total_minutes']:,}", border=True)
c3.metric("Years covered", h["years_covered"], border=True)
c4.metric("Data through", h["last_date"], border=True)

st.header("What we found")
k = load("key_results.json")
items = list(findings(k).items())
badges = verdicts(k)
for row in (items[:3], items[3:]):
    cols = st.columns(3)
    for col, (title, text) in zip(cols, row, strict=False):
        with col.container(border=True, height="stretch"):
            st.markdown(f'<div class="ttc-card-title">{title}</div>', unsafe_allow_html=True)
            label, color = badges[title]
            st.badge(label, color=color)
            st.write(text)

st.header("When do delays happen?")
hm = load("hour_dow_heatmap.parquet")
c1, c2 = st.columns([3, 2])
line = c1.segmented_control(
    "Line", list(LINE_NAMES)[:3], format_func=LINE_NAMES.get, default="YU", key="heat_line"
)
measure = c2.segmented_control("Measure", ["minutes", "incidents"], default="minutes")
line, measure = line or "YU", measure or "minutes"
grid = hm[hm["line"] == line].pivot(index="dow", columns="hour", values=measure)
grid.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig = px.imshow(
    grid,
    color_continuous_scale="Blues",
    aspect="auto",
    labels=dict(x="Hour of day", y="", color=f"Delay {measure}"),
)
fig.update_traces(xgap=2, ygap=2, hovertemplate="%{y} %{x}:00<br>%{z:,} " + measure)
chart(fig, height=340, margin=dict(t=16))
st.caption(f"Total delay {measure} per weekday and hour, all years, {LINE_NAMES[line]}.")
