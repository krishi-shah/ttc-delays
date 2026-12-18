"""Unusual weeks: station spikes checked against the public record, and lasting level shifts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.data import ACTUAL_COLOR, FORECAST_COLOR, load, station_title

st.title("Unusual weeks")
st.write(
    "A station-week is flagged when its delay minutes exceed the median of the previous 26 "
    "weeks by more than 3 robust standard deviations. The biggest spikes were checked "
    "against news reports."
)

anom = load("anomalies.csv")
ctx = load("anomaly_context.csv")
top = anom.head(len(ctx)).merge(ctx, on=["station", "week_start"], how="left")
st.header("The biggest spikes, and what caused them")
for row in top.itertuples():
    with st.container(border=True):
        st.markdown(
            f"**{station_title(row.station)}, week of {row.week_start}**: "
            f"{row.minutes:,} delay minutes (usual level {row.baseline_median:.0f})"
        )
        if isinstance(row.what_happened, str):
            status = "Matched" if row.status == "Matched" else "Not independently confirmed"
            link = f" · [source]({row.source})" if isinstance(row.source, str) else ""
            st.write(row.what_happened)
            st.caption(f"{status}{link}")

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
fig.update_layout(
    hovermode="x unified",
    yaxis_title="Delay minutes per week",
    legend=dict(orientation="h", y=-0.15),
    margin=dict(l=10, r=10, t=10, b=10),
    height=380,
)
st.plotly_chart(fig, width="stretch")
st.caption(
    f"{station_title(station)}: {len(spikes)} flagged weeks out of {len(s)}. The threshold is "
    "blank for the first weeks, while there is not yet enough history to judge."
)

shifts = load("level_shifts.csv")
mine = shifts[shifts["station"] == station]
if len(mine):
    st.markdown("**Lasting level shifts at this station**")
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
