import json

import pandas as pd
import pytest

import config
from src.report_numbers import key_results


@pytest.fixture
def reports(tmp_path):
    m = tmp_path / "metrics"
    a = tmp_path / "app"
    m.mkdir()
    a.mkdir()
    (a / "headline.json").write_text(
        json.dumps(
            {
                "total_incidents": 1000,
                "total_minutes": 5000,
                "years_covered": 3,
                "first_date": "2019-01-01",
                "last_date": "2021-06-30",
            }
        )
    )
    pd.DataFrame(
        {
            "model": ["seasonal_naive", "hist_mean", "lightgbm", "lightgbm"],
            "line": ["ALL", "ALL", "ALL", "YU"],
            "mae": [4.0, 3.0, 3.2, 9.9],
            "rmse": [10.0, 8.0, 8.5, 9.9],
            "mae_skill_vs_naive": [0.0, 0.25, 0.2, 0.9],
            "n_folds": [2, 2, 2, 2],
        }
    ).to_csv(m / "forecast_results.csv", index=False)
    o1, o2 = pd.Timestamp("2025-01-06", tz="UTC"), pd.Timestamp("2025-02-03", tz="UTC")
    rows = []
    # fold 1: lgbm err 1, naive err 2, hist err 0.5 ; fold 2: lgbm 1, naive 3, hist 2
    for origin, errs in [
        (o1, {"lightgbm": 1, "seasonal_naive": 2, "hist_mean": 0.5}),
        (o2, {"lightgbm": 1, "seasonal_naive": 3, "hist_mean": 2}),
    ]:
        for model, e in errs.items():
            rows.append(
                dict(model=model, line="YU", origin=origin, timestamp=origin, y=0.0, yhat=float(e))
            )
    pd.DataFrame(rows).to_parquet(m / "backtest_predictions.parquet")
    pd.DataFrame({"line": ["YU", "ALL"], "coverage": [0.9, 0.85], "nominal": [0.8, 0.8]}).to_csv(
        m / "interval_coverage.csv", index=False
    )
    pd.DataFrame(
        {
            "effect": [0.02, 0.06],
            "ci_low": [-0.01, 0.05],
            "ci_high": [0.05, 0.07],
            "placebo_p": [0.1, 0.0],
            "baseline_mean": [0.1, 0.15],
            "radius_km": [1.0, 0.5],
            "n_treated_stations": [3, 1],
            "label": ["main", "radius_0.5km"],
        }
    ).to_csv(m / "did_results.csv", index=False)
    pd.DataFrame(
        {
            "label": ["main"] * 5 + ["radius_0.5km"] * 5,
            "draw": list(range(5)) * 2,
            "effect": [0.0] * 10,
        }
    ).to_csv(m / "placebo_draws.csv", index=False)
    pd.DataFrame(
        {
            "line": ["YU", "SHP"],
            "effect": [90.0, 3.0],
            "ci_low": [-40.0, -4.0],
            "ci_high": [220.0, 10.0],
            "p_value": [0.2, 0.4],
            "n_storm_days": [31, 31],
        }
    ).to_csv(m / "snow_effects.csv", index=False)
    pd.DataFrame(
        {
            "model": ["seasonal_naive", "lightgbm"],
            "line": ["ALL", "ALL"],
            "mae": [4.0, 2.8],
            "rmse": [1.0, 1.0],
            "mae_skill_vs_naive": [0.0, 0.3],
            "n_folds": [2, 2],
        }
    ).to_csv(m / "forecast_results_observed_weather.csv", index=False)
    pd.DataFrame(
        {
            "model": ["hist_rate", "lightgbm_risk"],
            "line": ["ALL", "ALL"],
            "base_rate": [0.05, 0.05],
            "brier": [0.04, 0.036],
            "brier_skill": [0.0, 0.1],
            "auc": [0.70, 0.75],
            "avg_precision": [0.12, 0.15],
            "precision_top": [0.15, 0.2],
            "lift_top": [3.0, 4.0],
            "n_folds": [2, 2],
        }
    ).to_csv(m / "risk_results.csv", index=False)
    pd.DataFrame(
        {
            "station": ["A", "B", "C"],
            "week_start": ["2020-01-06"] * 3,
            "what_happened": ["x"] * 3,
            "status": ["Matched", "Matched", "Not confirmed"],
            "source": ["u", "u", ""],
        }
    ).to_csv(tmp_path / "anomaly_context.csv", index=False)
    # current top spikes: D is new and has not been checked yet
    pd.DataFrame(
        {
            "station": ["A", "D", "B", "C"],
            "week_start": ["2020-01-06"] * 4,
            "minutes": [900, 800, 700, 600],
        }
    ).to_csv(m / "anomalies.csv", index=False)
    pd.DataFrame(
        {
            "station": ["A", "B"],
            "change_week": ["2021-01-04", "2022-01-03"],
            "mean_before": [1, 2],
            "mean_after": [3, 4],
        }
    ).to_csv(m / "level_shifts.csv", index=False)
    return tmp_path


def test_key_results_extra_sections(reports):
    k = key_results(reports)
    assert k["forecast"]["lightgbm_skill_observed_weather"] == pytest.approx(0.3)
    r = k["risk"]
    assert r["threshold_min"] == config.MAJOR_DELAY_MIN
    assert r["base_rate"] == pytest.approx(0.05)
    assert r["brier_skill"] == pytest.approx(0.1)
    assert r["auc"] == {"hist_rate": 0.70, "lightgbm_risk": 0.75}
    assert r["precision_top"] == {"hist_rate": 0.15, "lightgbm_risk": 0.2}
    assert r["lift_top"] == {"hist_rate": 3.0, "lightgbm_risk": 4.0}
    assert k["anomalies"] == {"top_n": 4, "checked": 3, "matched": 2, "level_shifts": 2}


def test_key_results_headline_override(reports):
    h = {
        "total_incidents": 7,
        "total_minutes": 9,
        "years_covered": 1,
        "first_date": "2025-01-06",
        "last_date": "2025-03-02",
    }
    assert key_results(reports, headline=h)["data"]["incidents"] == 7


def test_key_results_from_fixture_reports(reports):
    k = key_results(reports)
    assert k["data"] == {
        "incidents": 1000,
        "delay_minutes": 5000,
        "years_covered": 3,
        "first_year": 2019,
        "last_date": "2021-06-30",
    }
    f = k["forecast"]
    assert f["lightgbm_skill_vs_naive"] == pytest.approx(0.2)
    assert f["hist_mean_skill_vs_naive"] == pytest.approx(0.25)
    assert f["mae"] == {"seasonal_naive": 4.0, "hist_mean": 3.0, "lightgbm": 3.2}
    assert f["n_folds"] == 2
    assert f["folds_lightgbm_beats_naive"] == 2
    assert f["folds_lightgbm_beats_hist_mean"] == 1
    assert f["interval_coverage"] == pytest.approx(0.85)
    assert f["interval_nominal"] == pytest.approx(0.8)
    g = k["game_nights"]
    assert g["effect"] == 0.02 and g["ci_low"] == -0.01 and g["ci_high"] == 0.05
    assert g["placebo_p"] == 0.1 and g["radius_km"] == 1.0 and g["treated_stations"] == 3
    assert g["pct_of_baseline"] == pytest.approx(0.2)
    assert g["closest"]["effect"] == 0.06 and g["closest"]["radius_km"] == 0.5
    assert g["closest"]["pct_of_baseline"] == pytest.approx(0.4)
    assert g["placebo_draws"] == 5
    s = k["snow"]
    assert s["largest"]["line"] == "YU" and s["smallest"]["line"] == "SHP"
    assert s["n_significant"] == 0
    assert s["by_line"]["YU"]["effect"] == 90.0
