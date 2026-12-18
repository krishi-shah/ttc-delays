"""Tests for project-wide configuration."""

import pandas as pd
import pytest

import config


def test_paths_are_under_root():
    for p in (config.DATA_RAW, config.DATA_PROCESSED, config.REPORTS, config.APP_DATA):
        assert p.is_relative_to(config.ROOT)


def test_seed():
    assert config.SEED == 42


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("YU", "YU"),
        (" yu ", "YU"),
        ("YUS", "YU"),
        ("Line 1", "YU"),
        ("B/D", "BD"),
        ("BD", "BD"),
        ("Bloor-Danforth", "BD"),
        ("SHP", "SHP"),
        ("4", "SHP"),
        ("SRT", "SRT"),
        ("YU/BD", "MULTI"),
        ("YU / BD", "MULTI"),
        ("BD/YU", "MULTI"),
        ("YU-BD", "MULTI"),
        # real values seen in the 2024 and since-2025 subway files
        ("YUS/BD", "MULTI"),
        ("YU/BD/SHP", "MULTI"),
        ("BD/YUS/SHP/FWLRT/ECLRT", "MULTI"),
        ("YU/BD LINES", "MULTI"),
        ("YU -BD LINES", "MULTI"),
        ("YU & BD", "MULTI"),
        ("LINE1/2", "MULTI"),
        ("LINE 2 - BLOOR DANFORT", "BD"),
        ("LINE 2 BLOOR-DANFORTH", "BD"),
        ("BD LINE 2", "BD"),
        ("BLOOR DANFORTH", "BD"),
        ("EC", "OTHER"),
        ("95 YORK MILLS", "OTHER"),
        ("WOODBINE STN", "OTHER"),
        ("TRANSIT CONTROL", "OTHER"),
        ("999", "OTHER"),
        (None, "OTHER"),
        ("", "OTHER"),
    ],
)
def test_normalize_line(raw, expected):
    assert config.normalize_line(raw) == expected


def test_school_terms_ordered_and_cover_2019_2026():
    starts = [pd.Timestamp(s) for s, _ in config.SCHOOL_TERMS]
    assert starts == sorted(starts)
    assert starts[0].year <= 2014 and starts[-1].year >= 2026


def test_school_term_2025_26_dates():
    # Labour Day 2025 is Mon Sep 1, so school starts Tue Sep 2.
    # The last Friday of June 2026 is Jun 26.
    assert ("2025-09-02", "2026-06-26") in config.SCHOOL_TERMS
