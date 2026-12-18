import pandas as pd
import pytest

import config
from src.models import train

COLUMNS = ["model", "line", "mae", "rmse", "mae_skill_vs_naive", "n_folds"]
MODELS = {"seasonal_naive", "hist_mean", "prophet", "lightgbm"}


@pytest.fixture
def tmp_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    return tmp_path


@pytest.mark.slow
def test_train_quick_writes_reports(tmp_reports):
    train.main(["--quick", "--panel", str(config.DATA_SAMPLE / "panel_sample.parquet")])
    m = tmp_reports / "metrics"
    for name in [
        "forecast_results.csv",
        "interval_coverage.csv",
        "backtest_predictions.parquet",
        "forecast_next_week.parquet",
        "shap_importance.csv",
        "forecast_results_observed_weather.csv",
    ]:
        assert (m / name).exists(), name
    res = pd.read_csv(m / "forecast_results.csv")
    assert list(res.columns) == COLUMNS
    assert set(res.loc[res["line"] == "ALL", "model"]) == MODELS
    assert (res["n_folds"] == 3).all()

    cov = pd.read_csv(m / "interval_coverage.csv")
    assert list(cov.columns) == ["line", "coverage", "nominal"]
    assert "ALL" in set(cov["line"]) and (cov["nominal"] == 0.8).all()

    nxt = pd.read_parquet(m / "forecast_next_week.parquet")
    assert list(nxt.columns) == ["line", "timestamp", "yhat", "yhat_lo", "yhat_hi"]
    assert len(nxt) == len(config.FORECAST_LINES) * 168
    assert (nxt["yhat_lo"] <= nxt["yhat_hi"]).all() and (nxt["yhat"] >= 0).all()

    figs = tmp_reports / "figures"
    assert (figs / "shap_summary.png").exists()
    assert {p.name for p in figs.glob("forecast_week_*.png")} == {
        f"forecast_week_{ln}.png" for ln in config.FORECAST_LINES
    }


def test_future_frame_uses_climatology_and_known_lags():
    panel = pd.read_parquet(config.DATA_SAMPLE / "panel_sample.parquet")
    fut = train.future_frame(panel, events=None)
    last = panel["timestamp"].max()
    assert fut["timestamp"].min() == last + pd.Timedelta(hours=1)
    assert fut.groupby("line", observed=True).size().eq(168).all()
    # lag_168 of the first future hour is the last week's observed value at that hour
    yu = panel[panel["line"] == "YU"].set_index("timestamp")["delay_minutes"]
    first = fut[fut["line"] == "YU"].iloc[0]
    assert first["lag_168"] == yu.loc[first["timestamp"] - pd.Timedelta(hours=168)]
    assert fut["temp_c"].notna().all()
    assert "delay_minutes" not in fut.columns


@pytest.mark.slow
def test_risk_quick_writes_reports(tmp_reports):
    from src.models import risk

    res = risk.main(["--quick", "--panel", str(config.DATA_SAMPLE / "panel_sample.parquet")])
    m = tmp_reports / "metrics"
    assert set(res["model"]) == {"hist_rate", "lightgbm_risk"}
    assert (m / "risk_results.csv").exists() and (m / "risk_predictions.parquet").exists()
    nxt = pd.read_parquet(m / "risk_next_week.parquet")
    assert list(nxt.columns) == ["line", "timestamp", "p_major"]
    assert len(nxt) == len(config.FORECAST_LINES) * 168
    assert nxt["p_major"].between(0, 1).all()
    assert (tmp_reports / "figures" / "risk_calibration.png").exists()
