"""Station map sized by delay minutes, filterable by year and cause."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pydeck as pdk
import streamlit as st

from src.app.data import load, station_title
from src.app.ui import page_header

page_header(
    "Where delays happen",
    "Delay minutes by station. Narrow the years or pick causes to see where each kind of "
    "problem concentrates.",
    eyebrow="Explore",
)

syc = load("station_year_cause.parquet")
syc = syc[syc["lat"].notna()]
years = sorted(syc["year"].unique())
causes = syc.groupby("cause")["minutes"].sum().sort_values(ascending=False).index.tolist()
f1, f2 = st.columns([2, 3])
lo, hi = f1.select_slider("Years", options=years, value=(years[0], years[-1]))
chosen = f2.multiselect("Causes", causes, placeholder="All causes")
sel = syc[syc["year"].between(lo, hi)]
if chosen:
    sel = sel[sel["cause"].isin(chosen)]
st_tot = sel.groupby(["station", "lat", "lon"])[["minutes", "incidents"]].sum().reset_index()
if st_tot.empty or st_tot["minutes"].sum() == 0:
    st.info("No delay minutes for this selection.")
else:
    st_tot["name"] = st_tot["station"].map(station_title)
    m1, m2, m3 = st.columns(3)
    m1.metric("Delay minutes", f"{int(st_tot['minutes'].sum()):,}", border=True)
    m2.metric("Incidents", f"{int(st_tot['incidents'].sum()):,}", border=True)
    m3.metric("Stations with delays", f"{int((st_tot['minutes'] > 0).sum())}", border=True)
    st_tot["radius"] = 40 + 600 * (st_tot["minutes"] / st_tot["minutes"].max()) ** 0.5
    layer = pdk.Layer(
        "ScatterplotLayer",
        st_tot,
        get_position=["lon", "lat"],
        get_radius="radius",
        get_fill_color=[37, 125, 224, 170],
        get_line_color=[255, 255, 255],
        line_width_min_pixels=1,
        stroked=True,
        pickable=True,
    )
    view = pdk.ViewState(latitude=43.70, longitude=-79.40, zoom=10.3)
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view,
            map_style=None,
            tooltip={"text": "{name}\n{minutes} delay minutes\n{incidents} incidents"},
        ),
        height=520,
    )
    st.caption(f"Circle area is proportional to delay minutes, {lo} to {hi}.")
    st.subheader("Stations with the most delay minutes")
    top = st_tot.sort_values("minutes", ascending=False).head(15)
    st.dataframe(
        top[["name", "minutes", "incidents"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": st.column_config.TextColumn("Station"),
            "minutes": st.column_config.ProgressColumn(
                "Delay minutes", format="%d", min_value=0, max_value=int(top["minutes"].max())
            ),
            "incidents": st.column_config.NumberColumn("Incidents", format="%d"),
        },
    )
