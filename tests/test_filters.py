"""Unit tests for the One-Euro adaptive low-pass filter."""

from __future__ import annotations

import random
import statistics

import pytest

from gesture_snake.filters import OneEuroFilter, OneEuroFilter2D


def test_rejects_non_positive_cutoffs() -> None:
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(d_cutoff=-1.0)


def test_reduces_steady_state_jitter() -> None:
    rng = random.Random(101)
    flt = OneEuroFilter(min_cutoff=1.2, beta=0.35, d_cutoff=1.0)
    raw_errors: list[float] = []
    flt_errors: list[float] = []
    for i in range(400):
        obs = rng.gauss(0.0, 0.05)
        est = flt.filter(obs, i / 60.0)
        if i >= 20:
            raw_errors.append(abs(obs))
            flt_errors.append(abs(est))
    assert statistics.fmean(flt_errors) < statistics.fmean(raw_errors) * 0.55


def test_tracks_fast_step_and_handles_duplicate_timestamps() -> None:
    flt = OneEuroFilter(min_cutoff=1.4, beta=0.8, d_cutoff=1.0)
    assert flt.filter(0.0, 0.0) == 0.0
    # Duplicate timestamp should safely return prior filtered value without ZeroDivisionError
    assert flt.filter(10.0, 0.0) == 0.0

    val = 0.0
    for i in range(1, 12):
        val = flt.filter(1.0, i / 30.0)
    assert val > 0.85

    flt.reset()
    assert flt.filter(3.5, 10.0) == 3.5


def test_filter_2d_tracks_pair() -> None:
    flt = OneEuroFilter2D(min_cutoff=1.5, beta=0.4)
    assert flt.filter(1.0, -2.0, 0.0) == (1.0, -2.0)
    x, y = flt.filter(1.2, -1.8, 0.033)
    assert 1.0 < x <= 1.2
    assert -2.0 < y <= -1.8
