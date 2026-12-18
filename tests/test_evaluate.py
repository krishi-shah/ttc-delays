import numpy as np
import pandas as pd
import pytest

import config
from src.models.evaluate import (
    backtest,
    mae,
    make_origins,
    rmse,
    skill,
    split,
    summarize,
)

TZ = config.TZ


@pytest.fixture
def panel_sample():
    """Synthetic two-line hourly panel spanning the 2025 spring DST change."""
    ts = pd.date_range("2025-01-01", "2025-04-30 23:00", freq="h", tz=TZ)
    rng = np.random.default_rng(config.SEED)
    parts = [
        pd.DataFrame({"line": line, "timestamp": ts, "delay_minutes": rng.poisson(3, len(ts))})
        for line in ["YU", "BD"]
    ]
    return pd.concat(parts, ignore_index=True)


class Constant:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def fit(self, train):
        self.n_train = len(train)
        return self

    def predict(self, future):
        return np.full(len(future), self.value, dtype=float)


class PeekGuard:
    """Fails if predict() could see the target."""

    name = "guard"

    def fit(self, train):
        return self

    def predict(self, future):
        assert "delay_minutes" not in future.columns
        return np.full(len(future), -5.0)


def test_origins_count_span_and_order():
    o = make_origins(pd.Timestamp("2026-11-30 23:00", tz=TZ))
    assert len(o) == config.N_FOLDS
    assert o == sorted(o)
    assert o[-1] - o[0] <= pd.Timedelta(days=365)
    assert all(t.day_of_week == 0 and t.hour == 0 and t.minute == 0 for t in o)
    assert all(str(t.tz) == TZ for t in o)
    # the last test week fits inside the data
    assert o[-1] + pd.Timedelta(days=7) <= pd.Timestamp("2026-12-01 00:00", tz=TZ)
    assert (o[1] - o[0]).days in (27, 28)  # 28 calendar days; DST may shift by an hour


def test_origins_latest_is_last_full_week():
    # last_ts Sunday 23:00 -> the week starting Monday 6 days earlier is complete
    o = make_origins(pd.Timestamp("2026-10-25 23:00", tz=TZ), n_folds=2)
    assert o[-1] == pd.Timestamp("2026-10-19 00:00", tz=TZ)
    assert o[0] == pd.Timestamp("2026-09-21 00:00", tz=TZ)


def test_split_never_leaks(panel_sample):
    for origin in [
        pd.Timestamp("2025-02-03", tz=TZ),
        pd.Timestamp("2025-03-03", tz=TZ),
        pd.Timestamp("2025-03-10", tz=TZ),
    ]:
        tr, te = split(panel_sample, origin)
        assert tr["timestamp"].max() < origin <= te["timestamp"].min()
        assert te.groupby("line").size().isin({167, 168, 169}).all()


def test_split_dst_week_has_167_hours(panel_sample):
    _, te = split(panel_sample, pd.Timestamp("2025-03-03", tz=TZ))  # contains 2025-03-09
    assert (te.groupby("line").size() == 167).all()


def test_split_drops_covid_window():
    ts = pd.date_range("2020-03-01", "2022-01-31 23:00", freq="h", tz=TZ)
    panel = pd.DataFrame({"line": "YU", "timestamp": ts, "delay_minutes": 1})
    tr, _ = split(panel, pd.Timestamp("2022-01-17", tz=TZ))
    local = tr["timestamp"].dt.tz_localize(None)
    assert not ((local >= "2020-03-15") & (local < "2022-01-01")).any()
    assert (local < "2020-03-15").any() and (local >= "2022-01-01").any()


def test_metrics_known_values():
    assert mae([0, 2], [1, 1]) == 1.0
    assert rmse([0, 2], [1, 1]) == 1.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert skill(8.0, 10.0) == pytest.approx(0.2)


def test_backtest_shapes_and_hides_target(panel_sample):
    origins = [pd.Timestamp("2025-03-03", tz=TZ), pd.Timestamp("2025-03-31", tz=TZ)]
    preds = backtest([Constant("seasonal_naive", 3.0), PeekGuard()], panel_sample, origins)
    assert set(preds.columns) >= {"model", "line", "origin", "timestamp", "y", "yhat"}
    assert (preds["yhat"] >= 0).all()  # negatives clipped
    per = preds.groupby(["model", "origin"]).size()
    assert per.loc[("guard", origins[0])] == 2 * 167
    assert per.loc[("guard", origins[1])] == 2 * 168
    assert (preds["timestamp"] >= preds["origin"]).all()


@pytest.fixture
def fake_preds():
    o1, o2 = pd.Timestamp("2025-03-03", tz=TZ), pd.Timestamp("2025-03-10", tz=TZ)
    rows = []
    for model, err in [("seasonal_naive", 2.0), ("lgbm", 1.0)]:
        for line, y in [("YU", 4.0), ("BD", 2.0)]:
            for o in (o1, o2):
                rows.append((model, line, o, o, y, y + err))
    return pd.DataFrame(rows, columns=["model", "line", "origin", "timestamp", "y", "yhat"])


def test_summarize_has_overall_row(fake_preds):
    s = summarize(fake_preds).set_index(["model", "line"])
    assert list(s.columns) == ["mae", "rmse", "mae_skill_vs_naive", "n_folds"]
    assert ("lgbm", "ALL") in s.index and ("seasonal_naive", "ALL") in s.index
    assert s.loc[("lgbm", "ALL"), "mae"] == 1.0
    assert s.loc[("lgbm", "YU"), "mae_skill_vs_naive"] == pytest.approx(0.5)
    assert s.loc[("seasonal_naive", "ALL"), "mae_skill_vs_naive"] == 0.0
    assert s.loc[("lgbm", "ALL"), "n_folds"] == 2


def test_split_masks_lags_that_reach_into_the_test_week():
    from src.features.build import LAG_COLS, add_lags

    ts = pd.date_range("2025-09-01", "2025-11-30 23:00", freq="h", tz=TZ)
    panel = add_lags(pd.DataFrame({"line": "YU", "timestamp": ts, "delay_minutes": 1}))
    origin = pd.Timestamp("2025-10-27", tz=TZ)  # week contains the 2025-11-02 fall-back
    _, te = split(panel, origin)
    assert len(te) == 169
    late = te["timestamp"] >= origin + pd.Timedelta(hours=168)
    assert late.sum() == 1
    assert te.loc[late, LAG_COLS].isna().all().all()
    assert te.loc[~late, LAG_COLS].notna().all().all()
