"""Shared pytest fixtures."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


@pytest.fixture
def sample_dir() -> Path:
    """Directory of small committed sample files used by tests."""
    return config.DATA_SAMPLE
