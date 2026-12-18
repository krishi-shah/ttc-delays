"""Next week: risk of a major delay per hour, and expected delay minutes, per line."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app.data import ACTUAL_COLOR, FORECAST_COLOR, LINE_NAMES, image, load

st.title("Next week")

fc = load("forecast_next_week.parquet")
risk = load("risk_next_week.parquet")
actual = load("last_week_actuals.parquet")
key = load("key_results.json")
r = key["risk"]
thr = f"{r['threshold_min']:g}"
start, end = fc["timestamp"].min(), fc["timestamp"].max()
st.caption(
    f"Forecast for {start:%a %d %b %Y} to {end:%a %d %b %Y}: the week after the latest "
    f"published delay data ({key['data']['last_date']}). The models use only information "
    "available in advance: past delays, the calendar, the game schedule and typical weather "
    "for the time of year."
)
lines = [ln for ln in LINE_NAMES if ln in set(fc["line"])]
line = st.radio("Line", lines, format_func=LINE_NAMES.get, horizontal=True)

tab_risk, tab_minutes = st.tabs([f"Risk of a {thr}+ minute delay", "Expected delay minutes"])

with tab_risk:
    rk = risk[risk["line"] == line].sort_values("timestamp")
    res = load("risk_results.csv")
    base = float(
        res.loc[(res["line"] == line) & (res["model"] == "hist_rate"), "base_rate"].iloc[0]
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rk["timestamp"],
            y=rk["p_major"],
            line=dict(color=FORECAST_COLOR, width=2),
            name="Risk model",
            hovertemplate="%{x|%a %d %b %H:00}: %{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(y=base, line=dict(color=ACTUAL_COLOR, width=1, dash="dot"))
    fig.update_layout(
        yaxis_title=f"Chance of {thr}+ delay minutes in the hour",
        yaxis_tickformat=".0%",
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Dotted line: how often an hour on {LINE_NAMES[line]} had {thr}+ delay minutes in "
        f"the backtest weeks ({base:.1%})."
    )
    top = rk.nlargest(8, "p_major").sort_values("timestamp")
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Riskiest hours this week**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Hour": top["timestamp"].dt.strftime("%a %d %b, %H:00"),
                    "Chance": top["p_major"].map("{:.0%}".format),
                }
            ),
            hide_index=True,
            width="stretch",
        )
    with c2:
        st.markdown("**How good is the risk model?**")
        tab = res[res["line"] == line].assign(
            Model=lambda d: d["model"].map(
                {"hist_rate": "Weekday-and-hour rate", "lightgbm_risk": "LightGBM risk model"}
            )
        )
        st.dataframe(
            tab[["Model", "auc", "precision_top", "lift_top", "brier_skill"]]
            .rename(
                columns={
                    "auc": "AUC",
                    "precision_top": "Hit rate, riskiest 10%",
                    "lift_top": "Lift",
                    "brier_skill": "Brier skill",
                }
            )
            .style.format(
                {
                    "AUC": "{:.3f}",
                    "Hit rate, riskiest 10%": "{:.0%}",
                    "Lift": "{:.1f}x",
                    "Brier skill": "{:+.1%}",
                }  # fmt: skip
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Backtest over {r['n_folds']} past weeks. AUC: how well the model ranks risky "
            "hours above calm ones (0.5 is a coin flip). Hit rate: share of the 10% "
            f"highest-risk hours that really had {thr}+ minutes of delay. Lift: hit rate "
            "divided by the average rate. Brier skill: improvement in probability accuracy "
            "over the weekday-and-hour rate."
        )
    with st.expander("Are the probabilities trustworthy? (calibration)"):
        st.image(image("risk_calibration.png"), width=520)
        st.caption(
            "Points near the diagonal mean a forecast of, say, 20% really comes true about "
            "20% of the time."
        )

with tab_minutes:
    f = fc[fc["line"] == line]
    a = actual[actual["line"] == line]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=f["timestamp"], y=f["yhat_hi"], line=dict(width=0), hoverinfo="skip", showlegend=False
        )  # fmt: skip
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
        )  # fmt: skip
    )
    fig.add_trace(
        go.Scatter(
            x=f["timestamp"],
            y=f["yhat"],
            line=dict(color=FORECAST_COLOR, width=2),
            name="Forecast (LightGBM)",
        )  # fmt: skip
    )
    fig.add_trace(
        go.Scatter(
            x=a["timestamp"],
            y=a["minutes"],
            line=dict(color=ACTUAL_COLOR, width=2),
            name="Last week, actual",
        )  # fmt: skip
    )
    fig.update_layout(
        hovermode="x unified",
        yaxis_title="Delay minutes per hour",
        legend=dict(orientation="h", y=-0.15),
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
    )
    st.plotly_chart(fig, width="stretch")

    res = load("forecast_results.csv")
    obs = load("forecast_results_observed_weather.csv")
    labels = {"seasonal_naive": "Same hour last week", "hist_mean": "Historical mean",
              "prophet": "Prophet", "lightgbm": "LightGBM"}  # fmt: skip
    tab = res[res["line"] == line].assign(model=lambda d: d["model"].map(labels))
    tab = tab.rename(columns={"model": "Model", "mae": "MAE (minutes)", "rmse": "RMSE",
                              "mae_skill_vs_naive": "Skill vs last week"})  # fmt: skip
    st.markdown("**How good is the minutes forecast?**")
    st.dataframe(
        tab[["Model", "MAE (minutes)", "RMSE", "Skill vs last week"]].style.format(
            {"MAE (minutes)": "{:.2f}", "RMSE": "{:.2f}", "Skill vs last week": "{:+.1%}"},
            na_rep="",
        ),
        width="stretch",
        hide_index=True,
    )
    o = obs[(obs["line"] == line) & (obs["model"] == "lightgbm")]["mae_skill_vs_naive"]
    st.caption(
        f"Rolling backtest over {int(res['n_folds'].max())} past weeks, with only weather "
        "knowable in advance."
        + (
            f" Given the week's actual weather, LightGBM's skill would be {o.iloc[0]:+.1%}: "
            "an upper bound no real forecast can reach."
            if len(o)
            else ""
        )
        + " Most hours have no delay, so the 10% quantile is 0 nearly everywhere."
    )
