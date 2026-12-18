"""TTC subway delays dashboard. Run: ``streamlit run src/app/streamlit_app.py``."""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="TTC subway delays", layout="wide")
st.navigation(
    [
        st.Page(HERE / "overview.py", title="Overview", default=True),
        st.Page(HERE / "pages" / "1_Map.py", title="Map"),
        st.Page(HERE / "pages" / "2_Forecast.py", title="Forecast"),
        st.Page(HERE / "pages" / "3_What_drives_delays.py", title="What drives delays"),
        st.Page(HERE / "pages" / "4_Game_nights_and_snow.py", title="Game nights and snow"),
    ]
).run()
