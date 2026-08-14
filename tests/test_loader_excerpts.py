"""Loader tests on excerpts cut from the supplied kit.

Each excerpt isolates one class of defect found in the real recordings, so these tests pin
down the loader's behaviour against actual sensor output rather than hand-made data. The
excerpts carry no ``video.mp4``, so every report legitimately contains one
``VIDEO_FILE_MISSING`` warning.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from helpers import codes, issues_of, one_issue

from weldtrainer.domain.loader import load_package
from weldtrainer.domain.quality import IssueCode, Severity

EXCERPT_NAMES = ("clean", "reordered", "gap", "spikes", "invalid_run", "angle_fold")

PackageFactory = Callable[[str], Path]


@pytest.mark.parametrize("name", EXCERPT_NAMES)
def test_every_excerpt_loads_without_raising(excerpt_package: PackageFactory, name: str) -> None:
    package = load_package(excerpt_package(name))

    assert len(package.stream) > 0
    assert package.report.render_text().strip()


def test_clean_excerpt_reports_nothing_but_the_absent_video(
    excerpt_package: PackageFactory,
) -> None:
    package = load_package(excerpt_package("clean"))
    report = package.report

    assert len(package.stream) == 200
    assert report.records_kept == 200
    assert not report.has_errors
    assert codes(report) == {IssueCode.VIDEO_FILE_MISSING}
    assert np.all(np.diff(package.stream.t_ms) > 0)


def test_reordered_excerpt_is_sorted_and_keeps_every_record(
    excerpt_package: PackageFactory,
) -> None:
    package = load_package(excerpt_package("reordered"))
    report = package.report

    issue = one_issue(report, IssueCode.TIME_NOT_MONOTONIC)
    assert issue.count == 10
    assert issue.severity is Severity.WARNING
    assert "160 ms" in issue.detail

    assert len(package.stream) == 51
    assert np.all(np.diff(package.stream.t_ms) > 0)
    assert not issues_of(report, IssueCode.TIME_DUPLICATE)


def test_gap_excerpt_reports_one_gap_of_490_ms(excerpt_package: PackageFactory) -> None:
    package = load_package(excerpt_package("gap"))

    issue = one_issue(package.report, IssueCode.STREAM_GAP)
    assert issue.severity is Severity.ERROR
    assert "490 ms" in issue.detail
    assert issue.last_t_ms is not None and issue.first_t_ms is not None
    assert issue.last_t_ms - issue.first_t_ms == 490
    assert len(package.stream) == 41


def test_spikes_excerpt_blanks_and_then_reconstructs_the_coordinates(
    excerpt_package: PackageFactory,
) -> None:
    package = load_package(excerpt_package("spikes"), max_interpolated_samples=3)
    report = package.report

    out_of_frame = one_issue(report, IssueCode.COORD_OUT_OF_FRAME)
    assert out_of_frame.count == 3
    assert out_of_frame.severity is Severity.ERROR

    repaired = {
        issue.detail.split(":")[0]: issue
        for issue in issues_of(report, IssueCode.SHORT_GAP_INTERPOLATED)
    }
    assert set(repaired) == {"x_px", "y_px"}
    assert repaired["x_px"].count == 3
    assert repaired["y_px"].count == 3
    assert np.all(np.isfinite(package.stream.x_px))
    assert np.all(np.isfinite(package.stream.y_px))


def test_spikes_excerpt_keeps_the_holes_when_interpolation_is_disabled(
    excerpt_package: PackageFactory,
) -> None:
    package = load_package(excerpt_package("spikes"), max_interpolated_samples=0)

    assert one_issue(package.report, IssueCode.COORD_OUT_OF_FRAME).count == 3
    assert not issues_of(package.report, IssueCode.SHORT_GAP_INTERPOLATED)
    assert int(np.count_nonzero(~np.isfinite(package.stream.x_px))) == 3
    assert int(np.count_nonzero(~np.isfinite(package.stream.y_px))) == 3


def test_invalid_run_excerpt_keeps_coordinates_and_leaves_the_long_hole_alone(
    excerpt_package: PackageFactory,
) -> None:
    package = load_package(excerpt_package("invalid_run"))
    report = package.report
    stream = package.stream

    flagged = one_issue(report, IssueCode.MEASUREMENT_INVALID_FLAG)
    assert flagged.count == 71
    assert flagged.severity is Severity.INFO

    nulls = {
        issue.detail.split(":")[0]: issue
        for issue in issues_of(report, IssueCode.NULL_IN_OPTIONAL_FIELD)
    }
    assert nulls["angle_deg"].count == 71
    assert nulls["dist_mm"].count == 71
    assert nulls["angle_deg"].severity is Severity.INFO

    # The confidence flag alone must not cost us the trajectory: only the rangefinder and the
    # angle sensor dropped out, the camera kept tracking.
    assert len(stream) == 101
    assert np.all(np.isfinite(stream.x_px))
    assert np.all(np.isfinite(stream.y_px))

    # 71 samples is far longer than the interpolation threshold, so the hole stays a hole.
    assert int(np.count_nonzero(~np.isfinite(stream.angle_deg))) == 71
    assert not issues_of(report, IssueCode.SHORT_GAP_INTERPOLATED)


def test_angle_fold_excerpt_folds_readings_past_the_vertical(
    excerpt_package: PackageFactory,
) -> None:
    package_dir = excerpt_package("angle_fold")
    recorded = [
        json.loads(line)["angle_deg"]
        for line in package_dir.joinpath("metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    peak_index = int(np.argmax(recorded))
    assert recorded[peak_index] == pytest.approx(90.8)

    package = load_package(package_dir)
    issue = one_issue(package.report, IssueCode.ANGLE_FOLDED)

    assert issue.count == 21
    assert issue.severity is Severity.WARNING
    assert "0.8 deg" in issue.detail
    assert float(np.nanmax(package.stream.angle_deg)) <= 90.0
    assert float(package.stream.angle_deg[peak_index]) == pytest.approx(89.2)
