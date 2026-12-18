import numpy as np
import pandas as pd
import pytest

import config
from src.features.build import add_calendar, add_lags
from src.models.evaluate import backtest, split
from src.models.risk import HistoricalRate, LGBMRisk, risk_metrics, summarize_risk

TZ = config.TZ


@pytest.fixture(scope="module")
def panel():
    """10 weeks, two lines. A major delay (>= 15 min) happens mostly in weekday rush hours,
    and more often on weeks after a busy week (so recent lags carry signal)."""
    ts = pd.date_range("2025-04-07", "2025-06-15 23:00", freq="h", tz=TZ)
    rng = np.random.default_rng(config.SEED)
    rush = ts.hour.isin([7, 8, 16, 17, 18]) & (ts.day_of_week < 5)
    parts = []
    for line, p_rush in [("YU", 0.6), ("BD", 0.3)]:
        major = rng.random(len(ts)) < np.where(rush, p_rush, 0.01)
        parts.append(
            pd.DataFrame(
                {
                    "line": line,
                    "timestamp": ts,
                    "delay_minutes": np.where(major, 20.0, rng.poisson(1, len(ts))),
                    "incident_count": 0,
                    "temp_c": rng.normal(12, 5, len(ts)),
                    "precip_mm": 0.0,
                    "snow_on_ground_cm": 0.0,
                    "snowstorm_day": 0,
                    "extreme_cold": 0,
                    "game_in_progress": 0,
                    "hours_to_event_start": np.nan,
                    "hours_since_event_end": np.nan,
                }
            )
        )
    return add_lags(add_calendar(pd.concat(parts, ignore_index=True)))


def test_risk_metrics_known_values():
    event = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.1, 0.1, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1])
    m = risk_metrics(event, p, top_share=0.2)
    assert m["base_rate"] == pytest.approx(0.2)
    assert m["brier"] == pytest.approx(np.mean((p - event) ** 2))
    assert m["auc"] == pytest.approx(1.0)
    assert m["avg_precision"] == pytest.approx(1.0)
    assert m["precision_top"] == pytest.approx(1.0)  # the 2 riskiest hours were both major
    assert m["lift_top"] == pytest.approx(5.0)


def test_historical_rate_is_cell_frequency(panel):
    train, test = split(panel, pd.Timestamp("2025-06-09", tz=TZ))
    m = HistoricalRate().fit(train)
    p = m.predict(test)
    assert ((p >= 0) & (p <= 1)).all()
    t = train.assign(line=train["line"].astype(str))
    cell = t[(t["line"] == "YU") & (t["dow"] == 0) & (t["hour"] == 8)]
    expect = (cell["delay_minutes"] >= config.MAJOR_DELAY_MIN).mean()
    row = (test["line"].astype(str) == "YU") & (test["dow"] == 0) & (test["hour"] == 8)
    assert p[row.to_numpy()][0] == pytest.approx(expect)


def test_lgbm_risk_probabilities_and_signal(panel):
    train, test = split(panel, pd.Timestamp("2025-06-09", tz=TZ))
    future = test.drop(columns=["delay_minutes", "incident_count"])
    p = LGBMRisk().fit(train).predict(future)
    assert ((p >= 0) & (p <= 1)).all()
    event = (test["delay_minutes"] >= config.MAJOR_DELAY_MIN).to_numpy()
    assert risk_metrics(event, p)["auc"] > 0.85


def test_risk_backtest_summary_has_skill_vs_hist_rate(panel):
    origins = [pd.Timestamp("2025-06-02", tz=TZ), pd.Timestamp("2025-06-09", tz=TZ)]
    preds = backtest([HistoricalRate(), LGBMRisk()], panel, origins)
    s = summarize_risk(preds)
    assert set(s["model"]) == {"hist_rate", "lightgbm_risk"}
    assert {"YU", "BD", "ALL"} <= set(s["line"])
    base = s[(s["model"] == "hist_rate")]
    assert np.allclose(base["brier_skill"], 0.0)
    assert {
        "brier",
        "auc",
        "avg_precision",
        "precision_top",
        "lift_top",
        "base_rate",
        "n_folds",
    } <= set(s.columns)
    assert (s["n_folds"] == 2).all()


def test_major_threshold_is_inclusive():
    from src.models.risk import is_major

    assert is_major([14.9, 15, 16]).tolist() == [False, True, True]
