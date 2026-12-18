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


def test_five_pages():
    assert len(PAGES) == 5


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
