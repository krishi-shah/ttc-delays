"""Causal estimates: game nights (difference in differences) and snowstorms."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st

from src.app.data import did_sentence, image, load, snow_sentence
from src.app.ui import page_header

page_header(
    "Do game nights and snowstorms cause delays?",
    "Two causal questions, each answered against a comparison group and checked with a "
    "placebo test, so a pattern that could arise by chance is not reported as an effect.",
    eyebrow="Explore",
)

st.header("Game nights")
did = load("did_results.csv")
main = did[did["label"] == "main"].iloc[0]
st.info(did_sentence(main), icon=":material/sports_hockey:")
with st.expander("Other radii"):
    for _, r in did[did["label"] != "main"].iterrows():
        st.write(did_sentence(r))
table = did.rename(
    columns={
        "radius_km": "Radius (km)",
        "n_treated_stations": "Treated stations",
        "effect": "Effect (min per station-hour)",
        "ci_low": "95% CI low",
        "ci_high": "95% CI high",
        "placebo_p": "Placebo p",
        "baseline_mean": "Usual level",
    }
)
st.dataframe(
    table[
        [
            "Radius (km)",
            "Treated stations",
            "Effect (min per station-hour)",
            "95% CI low",
            "95% CI high",
            "Usual level",
            "Placebo p",
        ]
    ].round(3),
    width="stretch",
    hide_index=True,
)
st.image(image("event_study_games.png"), width="stretch")
st.caption(
    "Difference in differences on station-hours: stations near Scotiabank Arena and Rogers "
    "Centre against stations more than 5 km away, with station and hour fixed effects. "
    "The placebo p-value comes from moving every game to a random non-game date 200 times."
)

st.header("Snowstorms")
snow = load("snow_effects.csv")
for _, r in snow.iterrows():
    st.markdown(f"- {snow_sentence(r)}")
st.image(image("snow_effects.png"), width="stretch")
st.caption(
    "Each snowstorm day (10 cm or more at Pearson) compared with calm days on the same weekday, "
    "month and year."
)
