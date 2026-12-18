"""Station map sized by delay minutes, filterable by year and cause."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pydeck as pdk
import streamlit as st

from src.app.data import load

st.title("Where delays happen")

syc = load("station_year_cause.parquet")
syc = syc[syc["lat"].notna()]
years = sorted(syc["year"].unique())
lo, hi = st.select_slider("Years", options=years, value=(years[0], years[-1]))
causes = syc.groupby("cause")["minutes"].sum().sort_values(ascending=False).index.tolist()
chosen = st.multiselect("Causes (empty = all)", causes)
sel = syc[syc["year"].between(lo, hi)]
if chosen:
    sel = sel[sel["cause"].isin(chosen)]
st_tot = sel.groupby(["station", "lat", "lon"])[["minutes", "incidents"]].sum().reset_index()
if st_tot.empty or st_tot["minutes"].sum() == 0:
    st.info("No delay minutes for this selection.")
else:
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
            tooltip={"text": "{station}\n{minutes} delay minutes\n{incidents} incidents"},
        )
    )
    st.caption(f"Circle area is proportional to delay minutes, {lo} to {hi}.")
    st.dataframe(
        st_tot.sort_values("minutes", ascending=False)[["station", "minutes", "incidents"]]
        .head(15)
        .reset_index(drop=True),
        use_container_width=True,
    )
