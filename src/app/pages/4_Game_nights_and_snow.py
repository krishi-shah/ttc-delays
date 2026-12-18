"""Causal estimates: game nights (difference in differences) and snowstorms."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st

from src.app.data import did_sentence, image, load, snow_sentence

st.title("Do game nights and snowstorms cause delays?")

st.header("Game nights")
did = load("did_results.csv")
main = did[did["label"] == "main"].iloc[0]
st.markdown(f"**{did_sentence(main)}**")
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
    table[list(table.columns[table.columns.str.contains("[A-Z]", regex=True)])].round(3),
    use_container_width=True,
    hide_index=True,
)
st.image(image("event_study_games.png"), use_container_width=True)
st.caption(
    "Difference in differences on station-hours: stations near Scotiabank Arena and Rogers "
    "Centre against stations more than 5 km away, with station and hour fixed effects. "
    "The placebo p-value comes from moving every game to a random non-game date 200 times."
)

st.header("Snowstorms")
snow = load("snow_effects.csv")
for _, r in snow.iterrows():
    st.write(snow_sentence(r))
st.image(image("snow_effects.png"), use_container_width=True)
st.caption(
    "Each snowstorm day (10 cm or more at Pearson) compared with calm days on the same weekday, "
    "month and year."
)
