"""TTC subway delays dashboard. Run: ``streamlit run src/app/streamlit_app.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from src.app.data import LINE_NAMES, load

st.title("TTC subway delays: forecasts, causes and effects")
st.caption(
    "Toronto Open Data delay logs, Environment Canada weather and pro sports schedules. "
    "Everything here is precomputed in reports/; the app calls no live APIs."
)

h = load("headline.json")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delay incidents", f"{h['total_incidents']:,}")
c2.metric("Delay minutes", f"{h['total_minutes']:,}")
c3.metric("Years covered", h["years_covered"])
c4.metric("Data through", h["last_date"])

st.header("When do delays happen?")
hm = load("hour_dow_heatmap.parquet")
line = st.radio(
    "Line", list(LINE_NAMES)[:3], format_func=LINE_NAMES.get, horizontal=True, key="heat_line"
)
measure = st.radio("Measure", ["minutes", "incidents"], horizontal=True)
grid = hm[hm["line"] == line].pivot(index="dow", columns="hour", values=measure)
grid.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig = px.imshow(
    grid,
    color_continuous_scale="Blues",
    aspect="auto",
    labels=dict(x="Hour of day", y="", color=f"Delay {measure}"),
)
fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=330)
st.plotly_chart(fig, use_container_width=True)
st.caption(f"Total delay {measure} per weekday and hour, all years, {LINE_NAMES[line]}.")
