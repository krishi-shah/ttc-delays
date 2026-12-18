"""Next week's hourly forecast with a 10-90% band, against last week's actuals."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import plotly.graph_objects as go
import streamlit as st

from src.app.data import ACTUAL_COLOR, FORECAST_COLOR, LINE_NAMES, load

st.title("Next week's forecast")

fc = load("forecast_next_week.parquet")
actual = load("last_week_actuals.parquet")
lines = [ln for ln in LINE_NAMES if ln in set(fc["line"])]
line = st.radio("Line", lines, format_func=LINE_NAMES.get, horizontal=True)
f = fc[fc["line"] == line]
a = actual[actual["line"] == line]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=f["timestamp"], y=f["yhat_hi"], line=dict(width=0), hoverinfo="skip", showlegend=False
    )
)
fig.add_trace(
    go.Scatter(
        x=f["timestamp"],
        y=f["yhat_lo"],
        fill="tonexty",
        line=dict(width=0),
        fillcolor="rgba(37,125,224,0.18)",
        name="10-90% interval",
        hoverinfo="skip",
    )
)
fig.add_trace(
    go.Scatter(
        x=f["timestamp"],
        y=f["yhat"],
        line=dict(color=FORECAST_COLOR, width=2),
        name="Forecast (LightGBM)",
    )
)
fig.add_trace(
    go.Scatter(
        x=a["timestamp"],
        y=a["minutes"],
        line=dict(color=ACTUAL_COLOR, width=2),
        name="Last week, actual",
    )
)
fig.update_layout(
    hovermode="x unified",
    yaxis_title="Delay minutes per hour",
    legend=dict(orientation="h", y=-0.15),
    margin=dict(l=10, r=10, t=10, b=10),
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

res = load("forecast_results.csv")
labels = {
    "seasonal_naive": "Same hour last week",
    "hist_mean": "Historical mean",
    "prophet": "Prophet",
    "lightgbm": "LightGBM",
}
tab = res[res["line"] == line].assign(model=lambda d: d["model"].map(labels))
tab = tab.rename(
    columns={
        "model": "Model",
        "mae": "MAE (minutes)",
        "rmse": "RMSE",
        "mae_skill_vs_naive": "Skill vs last week",
    }
)
st.subheader("How good is the model?")
st.write(
    f"Rolling-origin backtest over {int(res['n_folds'].max())} test weeks, {LINE_NAMES[line]}: "
    "mean absolute error per hour (lower is better) and the share of error removed compared "
    "with repeating the same hour last week."
)
st.dataframe(
    tab[["Model", "MAE (minutes)", "RMSE", "Skill vs last week"]].style.format(
        {"MAE (minutes)": "{:.2f}", "RMSE": "{:.2f}", "Skill vs last week": "{:+.1%}"},
        na_rep="",
    ),
    use_container_width=True,
    hide_index=True,
)
st.write(
    "LightGBM beats repeating last week, but it is about as accurate as (on some lines "
    "slightly worse than) a simple historical "
    "average for each weekday and hour: most of the signal is the weekly rhythm."
)
st.caption(
    "Most hours have no delay at all, so the 10% quantile is 0 nearly everywhere; "
    "the band shows how bad an hour could plausibly get."
)
