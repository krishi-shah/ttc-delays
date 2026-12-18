import copy
import json
import re
from pathlib import Path

import pytest

from src.readme_results import END, START, render, update_readme

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "reports" / "key_results.json"
NUM = re.compile(r"-?\d+(?:\.\d+)?%?")


@pytest.fixture
def k():
    from tests.test_app import KEY as base

    k = copy.deepcopy(base)
    k["forecast"].update(
        {
            "mae": {"seasonal_naive": 3.92, "hist_mean": 3.02, "lightgbm": 3.05},
            "folds_lightgbm_beats_naive": 13,
            "interval_coverage": 0.928,
            "interval_nominal": 0.8,
        }
    )
    k["game_nights"]["closest"].update({"radius_km": 0.5, "treated_stations": 1})
    k["snow"].update({"by_line": {"YU": {"storm_days": 31}}})
    return k


def test_render_admits_when_lightgbm_loses(k):
    text = render(k)
    assert "not better than a simple average" in text
    k["forecast"]["lightgbm_skill_vs_naive"] = 0.25
    k["forecast"]["folds_lightgbm_beats_hist_mean"] = 10
    assert "not better than a simple average" not in render(k)


def test_render_risk_and_game_wording_follows_numbers(k):
    k["risk"]["brier_skill"] = -0.004
    assert "can't be predicted better" in render(k)
    k["risk"]["brier_skill"] = 0.05
    k["risk"]["auc"]["lightgbm_risk"] = 0.80
    assert "can't be predicted better" not in render(k)
    assert "no clear effect" in render(k).lower()


def test_update_readme_replaces_only_the_marked_section(tmp_path, k):
    readme = tmp_path / "README.md"
    readme.write_text(f"# T\n\n## Key results\n\n{START}\nold 99%\n{END}\n\n## Next\nkeep 42\n")
    update_readme(readme, k)
    text = readme.read_text()
    assert "old 99%" not in text and "keep 42" in text and render(k) in text
    update_readme(readme, k)
    assert readme.read_text() == text  # idempotent


@pytest.mark.skipif(not KEY.exists(), reason="reports/key_results.json not built")
def test_repo_readme_is_up_to_date():
    k = json.loads(KEY.read_text(encoding="utf-8"))
    assert render(k) in (ROOT / "README.md").read_text(encoding="utf-8")


def test_render_starts_with_a_summary_table_that_follows_the_numbers(k):
    k["data"].update({"incidents": 272777, "first_year": 2014, "last_date": "2026-10-31"})
    text = render(k)
    assert text.index("| Question |") < text.index("- **Forecasting")
    assert "272,777 delay incidents from 2014 to 2026-10-31" in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| Do home games"))
    assert "No clear effect" in row
    k["game_nights"].update(ci_low=0.01, ci_high=0.05)
    row = next(ln for ln in render(k).splitlines() if ln.startswith("| Do home games"))
    assert "Yes" in row
