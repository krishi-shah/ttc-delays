"""TTC subway delays dashboard. Run: ``streamlit run src/app/streamlit_app.py``."""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.app.data import load  # noqa: E402

REPO = "https://github.com/krishi-shah/ttc-delays"

st.set_page_config(page_title="TTC subway delays", page_icon=":material/subway:", layout="wide")
page = st.navigation(
    {
        "": [
            st.Page(HERE / "overview.py", title="Overview", icon=":material/dashboard:",
                    default=True),
        ],
        "Forecasts": [
            st.Page(HERE / "pages" / "2_Forecast.py", title="Next week",
                    icon=":material/event_upcoming:"),
        ],
        "Explore": [
            st.Page(HERE / "pages" / "1_Map.py", title="Map", icon=":material/map:"),
            st.Page(HERE / "pages" / "3_What_drives_delays.py", title="What drives delays",
                    icon=":material/insights:"),
            st.Page(HERE / "pages" / "4_Game_nights_and_snow.py", title="Game nights and snow",
                    icon=":material/ac_unit:"),
            st.Page(HERE / "pages" / "5_Unusual_weeks.py", title="Unusual weeks",
                    icon=":material/troubleshoot:"),
        ],
    }
)  # fmt: skip
with st.sidebar:
    st.markdown("**About this dashboard**")
    st.caption(f"Data through {load('headline.json')['last_date']} · refreshed monthly")
    st.caption(
        "Built from the City of Toronto's open delay logs, Environment Canada weather and pro "
        "sports schedules. Results are precomputed; the app calls no live APIs."
    )
    st.markdown(
        f":material/code: [Code on GitHub]({REPO})  \n"
        f":material/description: [Methodology]({REPO}/blob/main/docs/METHODOLOGY.md)"
    )
page.run()
