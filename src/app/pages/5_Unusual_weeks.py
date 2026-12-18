"""Unusual weeks: station spikes checked against the public record, and lasting level shifts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.data import ACTUAL_COLOR, FORECAST_COLOR, load, station_title
from src.app.ui import chart, page_header

page_header(
    "Unusual weeks",
    "A station-week is flagged when its delay minutes exceed the median of the previous 26 "
    "weeks by more than 3 robust standard deviations. The biggest spikes were checked "
    "against news reports.",
    eyebrow="Explore",
)

anom = load("anomalies.csv")
ctx = load("anomaly_context.csv")
top = anom.head(5).merge(ctx, on=["station", "week_start"], how="left")
st.header("The biggest spikes, and what caused them")
for row in top.itertuples():
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"**{station_title(row.station)}** · week of {row.week_start}")
        c2.markdown(
            f"<div style='text-align:right'><b>{row.minutes:,}</b> min "
            f"<span class='ttc-muted'>(usual {row.baseline_median:.0f})</span></div>",
            unsafe_allow_html=True,
        )
        if isinstance(row.what_happened, str):
            st.write(row.what_happened)
            link = f" · [source]({row.source})" if isinstance(row.source, str) else ""
            if row.status == "Matched":
                st.badge("Matched to a documented event", icon=":material/check:", color="green")
            else:
                st.badge("Not independently confirmed", color="gray")
            if link:
                st.caption(link.removeprefix(" · "))
        else:
            st.badge("Not yet checked", color="orange")

st.header("Explore a station")
sw = load("station_weekly.parquet")
stations = sorted(sw["station"].unique())
default = stations.index(top["station"].iloc[0]) if top["station"].iloc[0] in stations else 0
station = st.selectbox("Station", stations, index=default, format_func=station_title)
s = sw[sw["station"] == station].sort_values("week_start")
spikes = s[s["is_spike"]]
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=s["week_start"],
        y=s["minutes"],
        line=dict(color=ACTUAL_COLOR, width=1.5),
        name="Weekly delay minutes",
    )  # fmt: skip
)
fig.add_trace(
    go.Scatter(
        x=s["week_start"],
        y=s["threshold"],
        line=dict(color=FORECAST_COLOR, width=1.5, dash="dot"),
        name="Spike threshold",
    )  # fmt: skip
)
fig.add_trace(
    go.Scatter(
        x=spikes["week_start"],
        y=spikes["minutes"],
        mode="markers",
        marker=dict(color="#f47230", size=9, line=dict(color="white", width=2)),
        name="Flagged week",
    )  # fmt: skip
)
chart(fig, height=380, hovermode="x unified", yaxis_title="Delay minutes per week")
st.caption(
    f"{station_title(station)}: {len(spikes)} flagged weeks out of {len(s)}. The threshold is "
    "blank for the first weeks, while there is not yet enough history to judge."
)

shifts = load("level_shifts.csv")
mine = shifts[shifts["station"] == station]
if len(mine):
    st.subheader("Lasting level shifts at this station")
    st.dataframe(
        pd.DataFrame(
            {
                "Week of change": mine["change_week"],
                "Average before (min/week)": mine["mean_before"].round(1),
                "Average after (min/week)": mine["mean_after"].round(1),
            }
        ),
        hide_index=True,
    )
