"""Loader tests against the complete data kit.

The kit ships outside the repository, so these tests skip when it is not present — that is
the situation in CI. Locally they are the end-to-end check that the excerpt tests generalise
to the full recordings. Run them with ``pytest -v``; ``pytest -v -k "not kit"`` reproduces
the CI selection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from helpers import codes, issues_of, one_issue

from weldtrainer.domain.loader import load_exercise, load_package
from weldtrainer.domain.quality import IssueCode


def test_ghost_package_is_clean(kit_dir: Path) -> None:
    package = load_package(kit_dir / "ghost_01")

    assert len(package.stream) == 5638
    assert codes(package.report) == set()
    assert not package.report.has_errors
    assert np.all(np.diff(package.stream.t_ms) > 0)


def test_first_attempt_only_needs_the_angle_folded(kit_dir: Path) -> None:
    package = load_package(kit_dir / "attempt_01")

    assert len(package.stream) == 7655
    assert codes(package.report) == {IssueCode.ANGLE_FOLDED}
    issue = one_issue(package.report, IssueCode.ANGLE_FOLDED)
    assert issue.count == 21
    assert "0.8 deg" in issue.detail
    assert float(np.nanmax(package.stream.angle_deg)) <= 90.0


def test_second_attempt_shows_every_known_defect_and_loses_no_record(kit_dir: Path) -> None:
    package = load_package(kit_dir / "attempt_02")
    report = package.report

    assert len(package.stream) == 5457
    assert report.records_kept == 5457
    assert report.lines_read == 5457

    assert "firmware_rev" in one_issue(report, IssueCode.UNKNOWN_FIELD_IN_META).detail
    assert one_issue(report, IssueCode.TIME_NOT_MONOTONIC).count == 10
    assert not issues_of(report, IssueCode.TIME_DUPLICATE)
    assert np.all(np.diff(package.stream.t_ms) > 0)

    gap = one_issue(report, IssueCode.STREAM_GAP)
    assert "490 ms" in gap.detail

    assert one_issue(report, IssueCode.COORD_OUT_OF_FRAME).count == 3
    assert one_issue(report, IssueCode.MEASUREMENT_INVALID_FLAG).count == 71

    nulls = issues_of(report, IssueCode.NULL_IN_OPTIONAL_FIELD)
    assert sorted(issue.count for issue in nulls) == [71, 71]

    repaired = issues_of(report, IssueCode.SHORT_GAP_INTERPOLATED)
    assert sorted(issue.count for issue in repaired) == [3, 3]
    assert np.all(np.isfinite(package.stream.x_px))
    assert np.all(np.isfinite(package.stream.y_px))


def test_kit_exercise_loads_verbatim(kit_dir: Path) -> None:
    exercise = load_exercise(kit_dir / "exercise.json")

    assert exercise.exercise_id == "ex-line-01"
    assert len(exercise.seam_polyline_mm) == 4
    assert exercise.angle_range_deg == (70.0, 85.0)
    # Weights are passed through untouched; normalising them is the scoring layer's decision.
    assert exercise.weights == {
        "trajectory": 0.30,
        "angle": 0.25,
        "distance": 0.25,
        "speed": 0.20,
    }
