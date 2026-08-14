"""Tests for the exercise configuration loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from weldtrainer.domain.loader import ExerciseLoadError, load_exercise

VALID_EXERCISE: dict[str, Any] = {
    "exercise_id": "ex-line-01",
    "title": "Шов с плавным изгибом, нижнее положение",
    "seam_polyline_mm": [[40.0, 40.0], [110.0, 55.0], [230.0, 58.0]],
    "corridor_halfwidth_mm": 4.0,
    "angle_range_deg": [70.0, 85.0],
    "dist_range_mm": [2.0, 5.0],
    "speed_range_mm_s": [1.5, 4.0],
    "weights": {"trajectory": 0.3, "angle": 0.25, "distance": 0.25, "speed": 0.2},
    "score_rule": "share_of_length_in_range",
}


def write_exercise(tmp_path: Path, **overrides: Any) -> Path:
    """Write an exercise config with the given fields replaced.

    Args:
        tmp_path: Directory to write into.
        **overrides: Fields to replace in the valid baseline.

    Returns:
        Path to the written file.
    """
    payload = dict(VALID_EXERCISE)
    payload.update(overrides)
    path = tmp_path / "exercise.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_valid_exercise_is_returned_verbatim(tmp_path: Path) -> None:
    exercise = load_exercise(write_exercise(tmp_path))

    assert exercise.exercise_id == "ex-line-01"
    assert exercise.seam_polyline_mm == [(40.0, 40.0), (110.0, 55.0), (230.0, 58.0)]
    assert exercise.dist_range_mm == (2.0, 5.0)
    assert sum(exercise.weights.values()) == pytest.approx(1.0)


def test_unknown_field_is_kept_rather_than_rejected(tmp_path: Path) -> None:
    exercise = load_exercise(write_exercise(tmp_path, notes="draft"))

    assert exercise.model_extra == {"notes": "draft"}


def test_single_point_polyline_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ExerciseLoadError, match="at least 2 points"):
        load_exercise(write_exercise(tmp_path, seam_polyline_mm=[[40.0, 40.0]]))


def test_non_positive_corridor_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ExerciseLoadError, match="must be positive"):
        load_exercise(write_exercise(tmp_path, corridor_halfwidth_mm=0.0))


@pytest.mark.parametrize(
    "field_name", ["angle_range_deg", "dist_range_mm", "speed_range_mm_s"]
)
def test_inverted_range_is_rejected(tmp_path: Path, field_name: str) -> None:
    with pytest.raises(ExerciseLoadError, match="lo < hi"):
        load_exercise(write_exercise(tmp_path, **{field_name: [9.0, 1.0]}))


def test_missing_file_is_reported_plainly(tmp_path: Path) -> None:
    with pytest.raises(ExerciseLoadError, match="not found"):
        load_exercise(tmp_path / "nope.json")


def test_malformed_json_is_reported_plainly(tmp_path: Path) -> None:
    path = tmp_path / "exercise.json"
    path.write_text("{ not json", encoding="utf-8")

    with pytest.raises(ExerciseLoadError, match="not valid JSON"):
        load_exercise(path)
