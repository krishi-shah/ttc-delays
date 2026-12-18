"""Tests for the data pipeline orchestrator."""

import pytest

from src import pipeline


@pytest.fixture
def calls(monkeypatch):
    seen: list[str] = []
    fake = {name: (lambda n=name: seen.append(n)) for name in pipeline.ORDER}
    monkeypatch.setattr(pipeline, "STEPS", fake)
    return seen


def test_pipeline_step_order(calls):
    pipeline.run()
    assert calls == ["ttc", "clean_delays", "gtfs", "stations", "weather", "events", "features"]


def test_subset_runs_in_canonical_order(calls):
    pipeline.run(["events", "ttc"])
    assert calls == ["ttc", "events"]


def test_unknown_step_raises(calls):
    with pytest.raises(ValueError, match="nope"):
        pipeline.run(["ttc", "nope"])
    assert calls == []  # validated before anything runs


def test_every_step_has_a_callable():
    assert set(pipeline.ORDER) == set(pipeline.STEPS)
    assert all(callable(f) for f in pipeline.STEPS.values())
