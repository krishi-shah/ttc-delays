import json
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import config
from src.app.bundle import build_bundle

APP = Path(__file__).resolve().parents[1] / "src" / "app"
PAGES = [APP / "overview.py", *sorted((APP / "pages").glob("*.py"))]


@pytest.fixture(scope="module")
def sample_bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("app_bundle")
    build_bundle(
        out,
        delays=pd.read_parquet(config.DATA_SAMPLE / "delays_sample.parquet"),
        stations=pd.read_parquet(config.DATA_SAMPLE / "stations_sample.parquet"),
    )
    return out


def test_six_pages():
    assert len(PAGES) == 6


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs(page, sample_bundle, monkeypatch):
    monkeypatch.setenv("TTC_APP_DATA", str(sample_bundle))
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title or at.header


def test_app_never_imports_ingest():
    pattern = re.compile(r"\b(requests|statsapi|nba_api|src\.ingest)\b")
    for path in APP.rglob("*.py"):
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_data_reads_only_app_bundle(sample_bundle, monkeypatch):
    from src.app import data

    monkeypatch.setenv("TTC_APP_DATA", str(sample_bundle))
    assert data.app_dir() == sample_bundle
    monkeypatch.delenv("TTC_APP_DATA")
    assert data.app_dir() == config.APP_DATA


def _did(effect, lo, hi, p, n=3, radius=1.0, base=0.1):
    return pd.Series(
        dict(
            effect=effect,
            ci_low=lo,
            ci_high=hi,
            placebo_p=p,
            n_treated_stations=n,
            radius_km=radius,
            baseline_mean=base,
        )
    )


def test_did_sentence_no_clear_effect_when_ci_spans_zero():
    from src.app.data import did_sentence

    s = did_sentence(_did(0.0163, -0.0202, 0.0528, 0.095))
    assert "no clear effect" in s
    assert "0.016" in s and "-0.020" in s and "0.053" in s and "0.095" in s
    assert "within 1 km" in s


def test_did_sentence_effect_when_ci_excludes_zero():
    from src.app.data import did_sentence

    s = did_sentence(_did(0.06, 0.049, 0.070, 0.0, n=1, radius=0.5, base=0.152))
    assert "no clear effect" not in s
    assert "0 of" in s or "<" in s


def test_snow_sentence():
    from src.app.data import snow_sentence

    row = pd.Series(
        dict(line="YU", effect=97.56, ci_low=-48.08, ci_high=243.2, p_value=0.19, n_storm_days=31)
    )
    s = snow_sentence(row)
    assert "no clear effect" in s and "98" in s and "31" in s
    row2 = row.copy()
    row2[["ci_low", "ci_high"]] = [10.0, 200.0]
    assert "no clear effect" not in snow_sentence(row2)


def test_router_runs(sample_bundle, monkeypatch):
    monkeypatch.setenv("TTC_APP_DATA", str(sample_bundle))
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value.startswith("TTC subway delays")


def test_did_sentence_flags_placebo_hint():
    from src.app.data import did_sentence

    s = did_sentence(_did(0.0154, -0.0032, 0.0339, 0.01, n=8, radius=2.0))
    assert "no clear effect" in s and "placebo test hints" in s


KEY = {
    "data": {
        "incidents": 272777,
        "years_covered": 13,
        "first_year": 2014,
        "last_date": "2026-10-31",
        "delay_minutes": 1,
    },
    "forecast": {
        "lightgbm_skill_vs_naive": 0.21,
        "hist_mean_skill_vs_naive": 0.229,
        "lightgbm_skill_observed_weather": 0.224,
        "n_folds": 13,
        "folds_lightgbm_beats_hist_mean": 5,
    },
    "risk": {
        "threshold_min": 15,
        "base_rate": 0.045,
        "brier_skill": 0.03,
        "auc": {"hist_rate": 0.70, "lightgbm_risk": 0.74},
        "precision_top": {"hist_rate": 0.15, "lightgbm_risk": 0.19},
        "lift_top": {"hist_rate": 3.3, "lightgbm_risk": 4.2},
        "n_folds": 13,
    },
    "game_nights": {
        "effect": 0.016,
        "ci_low": -0.02,
        "ci_high": 0.053,
        "placebo_p": 0.095,
        "treated_stations": 3,
        "radius_km": 1.0,
        "closest": {"effect": 0.06, "pct_of_baseline": 0.39, "placebo_p": 0.0},
        "placebo_draws": 200,
    },
    "snow": {
        "n_significant": 0,
        "largest": {"line": "YU", "effect": 97.6},
        "smallest": {"line": "SHP", "effect": 3.3},
    },
    "anomalies": {"top_n": 5, "checked": 5, "matched": 4, "level_shifts": 48},
}


def test_findings_are_built_from_key_results():
    from src.app.data import findings

    f = findings(KEY)
    assert set(f) == {
        "Forecasting",
        "Major-delay risk",
        "Game nights",
        "Snowstorms",
        "Unusual weeks",
    }
    assert "21%" in f["Forecasting"] and "22.9%" in f["Forecasting"]
    assert "4.2" in f["Major-delay risk"] and "15" in f["Major-delay risk"]
    assert "no clear" in f["Game nights"].lower()
    assert "4 of the 5" in f["Unusual weeks"]
    assert "98" in f["Snowstorms"] and "none" in f["Snowstorms"].lower()


def test_risk_finding_admits_when_model_does_not_beat_baseline():
    from src.app.data import findings

    k = json.loads(json.dumps(KEY))
    k["risk"]["brier_skill"] = -0.01
    k["risk"]["auc"]["lightgbm_risk"] = 0.69
    assert "does not beat" in findings(k)["Major-delay risk"]


def test_station_title_case():
    from src.app.data import station_title

    assert station_title("MCCOWAN") == "McCowan"
    assert station_title("SHEPPARD WEST") == "Sheppard West"
    assert station_title("ST GEORGE") == "St George"


def test_load_sees_refreshed_file(tmp_path, monkeypatch):
    """A monthly refresh rewrites the bundle in a running app; cached reads must notice."""
    import os

    monkeypatch.setenv("TTC_APP_DATA", str(tmp_path))
    f = tmp_path / "headline.json"
    f.write_text('{"last_date": "2026-11-30"}', encoding="utf-8")
    from src.app import data

    assert data.load("headline.json")["last_date"] == "2026-11-30"
    f.write_text('{"last_date": "2026-12-31"}', encoding="utf-8")
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert data.load("headline.json")["last_date"] == "2026-12-31"


def test_verdicts_follow_the_numbers():
    import copy

    from src.app.data import findings, verdicts

    v = verdicts(KEY)
    assert list(v) == list(findings(KEY))
    assert v["Forecasting"] == ("No better than a simple average", "gray")
    assert v["Major-delay risk"] == ("Beats the usual rate", "green")  # fixture's model wins
    assert v["Game nights"] == ("No clear effect", "gray")
    assert v["Snowstorms"] == ("Not statistically clear", "gray")
    assert v["Unusual weeks"] == ("4 of 5 matched", "blue")

    k = copy.deepcopy(KEY)
    k["forecast"].update(lightgbm_skill_vs_naive=0.30, folds_lightgbm_beats_hist_mean=10)
    k["risk"]["brier_skill"] = -0.004
    k["game_nights"].update(ci_low=0.01, ci_high=0.05)
    k["snow"]["n_significant"] = 2
    v = verdicts(k)
    assert v["Forecasting"] == ("Beats both baselines", "green")
    assert v["Major-delay risk"] == ("No better than the usual rate", "gray")
    assert v["Game nights"] == ("Clear effect", "green")
    assert v["Snowstorms"] == ("2 lines clear", "green")


def test_committed_bundle_matches_the_app():
    """The app reads reports/app/key_results.json; it must have every key the app uses."""
    from src.app.data import findings, verdicts

    k = json.loads((config.APP_DATA / "key_results.json").read_text(encoding="utf-8"))
    assert findings(k) and verdicts(k)
    assert k == json.loads((config.REPORTS / "key_results.json").read_text(encoding="utf-8"))
