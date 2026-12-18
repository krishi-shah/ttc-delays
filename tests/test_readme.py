import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "reports" / "key_results.json"
NUM = re.compile(r"-?\d+(?:\.\d+)?%?")


def _section(text: str, heading: str) -> str:
    m = re.search(rf"^## {heading}\n(.*?)(?=^## )", text, flags=re.S | re.M)
    assert m, heading
    return m.group(1)


def _renderings(value) -> set[str]:
    out: set[str] = set()
    if isinstance(value, dict):
        for v in value.values():
            out |= _renderings(v)
    elif isinstance(value, bool):
        pass
    elif isinstance(value, (int, float)):
        for d in range(4):
            out.add(f"{value:.{d}f}")
            out.add(f"{abs(value):.{d}f}")
            out.add(f"{value * 100:.{d}f}%")
            out.add(f"{abs(value) * 100:.{d}f}%")
    elif isinstance(value, str):
        out |= set(NUM.findall(value))
    return out


@pytest.mark.skipif(not KEY.exists(), reason="reports/key_results.json not built")
def test_readme_numbers_traceable():
    allowed = _renderings(json.loads(KEY.read_text(encoding="utf-8")))
    section = _section((ROOT / "README.md").read_text(encoding="utf-8"), "Key results")
    section = re.sub(r"\]\([^)]*\)", "]", section)  # ignore link targets
    numbers = NUM.findall(section.replace(",", ""))
    assert numbers
    missing = [n for n in numbers if n not in allowed and n.lstrip("-") not in allowed]
    assert not missing, f"README Key results numbers not in key_results.json: {missing}"
