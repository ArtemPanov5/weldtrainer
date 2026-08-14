"""Tests for the invariants the data models enforce on their own."""

from __future__ import annotations

import numpy as np
import pytest

from weldtrainer.domain.models import MetricsStream


def build_stream(count: int = 3, **overrides: np.ndarray) -> MetricsStream:
    """Build a well-formed stream, with individual arrays replaceable.

    Args:
        count: Number of samples.
        **overrides: Arrays to substitute for the generated ones.

    Returns:
        The assembled stream.
    """
    arrays: dict[str, np.ndarray] = {
        "t_ms": np.arange(count, dtype=np.int64),
        "x_px": np.zeros(count, dtype=np.float64),
        "y_px": np.zeros(count, dtype=np.float64),
        "angle_deg": np.zeros(count, dtype=np.float64),
        "dist_mm": np.zeros(count, dtype=np.float64),
        "valid": np.ones(count, dtype=np.bool_),
    }
    arrays.update(overrides)
    return MetricsStream(**arrays)


def test_well_formed_stream_reports_its_length() -> None:
    assert len(build_stream(7)) == 7


def test_mismatched_array_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected 3 to match t_ms"):
        build_stream(3, dist_mm=np.zeros(2, dtype=np.float64))


def test_float_timestamps_are_rejected() -> None:
    # Unix milliseconds near 1.8e12 stay exact in float64 today but lose low-order digits
    # under arithmetic, so the stream insists on int64.
    with pytest.raises(ValueError, match="t_ms must have dtype int64"):
        build_stream(3, t_ms=np.zeros(3, dtype=np.float64))
