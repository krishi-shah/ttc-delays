"""TTC subway delays dashboard. Run: ``streamlit run src/app/streamlit_app.py``."""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/krishi-shah/ttc-delays"

st.set_page_config(page_title="TTC subway delays", layout="wide")
page = st.navigation(
    [
        st.Page(HERE / "overview.py", title="Overview", default=True),
        st.Page(HERE / "pages" / "2_Forecast.py", title="Next week"),
        st.Page(HERE / "pages" / "1_Map.py", title="Map"),
        st.Page(HERE / "pages" / "3_What_drives_delays.py", title="What drives delays"),
        st.Page(HERE / "pages" / "4_Game_nights_and_snow.py", title="Game nights and snow"),
        st.Page(HERE / "pages" / "5_Unusual_weeks.py", title="Unusual weeks"),
    ]
)
with st.sidebar:
    st.caption(
        "Toronto subway delay logs (City of Toronto Open Data), Environment Canada weather "
        "and pro sports schedules. Everything is precomputed; the app calls no live APIs."
    )
    st.markdown(f"[Code on GitHub]({REPO}) · [Methodology]({REPO}/blob/main/docs/METHODOLOGY.md)")
page.run()
