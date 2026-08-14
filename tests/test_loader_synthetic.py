"""Loader tests on hand-built packages, independent of the supplied kit.

These cover the rules that the kit happens not to exercise: malformed lines, wrong types,
records without a timestamp, duplicate timestamps, and the edges of the interpolation rule.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import codes, issues_of, one_issue

from weldtrainer.domain.loader import PackageLoadError, load_package
from weldtrainer.domain.quality import IssueCode, Severity

T0 = 1_000_100
PackageBuilder = Callable[..., Path]


def record(index: int, **overrides: Any) -> dict[str, Any]:
    """Build one well-formed metric record.

    Args:
        index: Sample index; the timestamp advances by 10 ms per index.
        **overrides: Fields to replace or, with a value of ``...``, to remove.

    Returns:
        The record as a JSON-ready dictionary.
    """
    sample: dict[str, Any] = {
        "t_ms": T0 + index * 10,
        "x_px": 400.0 + index,
        "y_px": 300.0 + index,
        "angle_deg": 78.0,
        "dist_mm": 3.4,
        "valid": True,
    }
    sample.update(overrides)
    return {key: value for key, value in sample.items() if value is not ...}


def test_unparseable_line_is_skipped_and_the_rest_survives(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0), "{not json at all", record(2)])
    )

    issue = one_issue(package.report, IssueCode.LINE_UNPARSEABLE)
    assert issue.count == 1
    assert issue.severity is Severity.ERROR
    assert issue.sample_lines == (2,)
    assert len(package.stream) == 2
    assert package.report.lines_read == 3


def test_json_array_line_is_reported_as_not_an_object(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0), "[1, 2, 3]", record(2)]))

    assert one_issue(package.report, IssueCode.LINE_NOT_OBJECT).count == 1
    assert len(package.stream) == 2


def test_records_without_a_usable_timestamp_are_dropped(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package(
            [record(0), record(1, t_ms=...), record(2, t_ms=None), record(3)]
        )
    )

    issue = one_issue(package.report, IssueCode.RECORD_DROPPED_NO_TIME)
    assert issue.count == 2
    assert issue.severity is Severity.ERROR
    assert package.report.records_parsed == 4
    assert package.report.records_kept == 2
    assert len(package.stream) == 2


def test_null_in_a_required_field_is_an_error_and_becomes_nan(
    make_package: PackageBuilder,
) -> None:
    package = load_package(make_package([record(0, x_px=None), record(1), record(2)]))

    issue = one_issue(package.report, IssueCode.NULL_IN_REQUIRED_FIELD)
    assert issue.count == 1
    assert issue.severity is Severity.ERROR
    assert issue.detail.startswith("x_px:")
    # Position 0 has no left-hand neighbour, so the hole is not interpolated away.
    assert not np.isfinite(package.stream.x_px[0])


def test_null_in_an_optional_field_is_only_informational(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0), record(1), record(2), record(3, angle_deg=None)])
    )

    issue = one_issue(package.report, IssueCode.NULL_IN_OPTIONAL_FIELD)
    assert issue.severity is Severity.INFO
    assert issue.count == 1
    assert not package.report.has_errors


def test_non_boolean_valid_flag_is_reported_and_treated_as_false(
    make_package: PackageBuilder,
) -> None:
    package = load_package(make_package([record(0, valid="yes"), record(1)]))

    issue = one_issue(package.report, IssueCode.BAD_TYPE)
    assert issue.detail.startswith("valid:")
    assert issue.severity is Severity.WARNING
    assert not bool(package.stream.valid[0])


def test_missing_valid_flag_is_reported_and_treated_as_false(
    make_package: PackageBuilder,
) -> None:
    package = load_package(make_package([record(0, valid=...), record(1)]))

    issue = one_issue(package.report, IssueCode.MISSING_FIELD_IN_RECORD)
    assert issue.severity is Severity.WARNING
    assert not bool(package.stream.valid[0])


def test_boolean_coordinate_is_rejected_rather_than_read_as_a_number(
    make_package: PackageBuilder,
) -> None:
    # bool is a subclass of int in Python: True must not quietly become 1.0.
    package = load_package(make_package([record(0, x_px=True), record(1), record(2)]))

    issue = one_issue(package.report, IssueCode.BAD_TYPE)
    assert issue.detail.startswith("x_px:")
    assert issue.severity is Severity.ERROR
    assert not np.isfinite(package.stream.x_px[0])


def test_unknown_field_in_a_record_is_reported_but_harmless(
    make_package: PackageBuilder,
) -> None:
    package = load_package(make_package([record(0, torch_temp_c=61.2), record(1)]))

    issue = one_issue(package.report, IssueCode.UNKNOWN_FIELD_IN_RECORD)
    assert issue.severity is Severity.INFO
    assert "torch_temp_c" in issue.detail
    assert len(package.stream) == 2


def test_unknown_field_in_meta_is_reported_but_harmless(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0), record(1)], meta_overrides={"firmware_rev": "0.9.3-beta"})
    )

    issue = one_issue(package.report, IssueCode.UNKNOWN_FIELD_IN_META)
    assert issue.severity is Severity.INFO
    assert "firmware_rev" in issue.detail
    assert package.meta.model_extra == {"firmware_rev": "0.9.3-beta"}


def test_duplicate_timestamps_are_reported_and_both_records_kept(
    make_package: PackageBuilder,
) -> None:
    package = load_package(
        make_package([record(0), record(1), record(1, x_px=999.0), record(2)])
    )

    issue = one_issue(package.report, IssueCode.TIME_DUPLICATE)
    assert issue.count == 1
    assert issue.severity is Severity.WARNING
    assert len(package.stream) == 4


def test_sorting_is_stable_across_equal_timestamps(make_package: PackageBuilder) -> None:
    # The out-of-order record forces a real sort; the three samples sharing t_ms must keep
    # their file order afterwards, or loading the same file twice could differ.
    package = load_package(
        make_package(
            [
                record(0, x_px=1.0),
                record(9, x_px=5.0),
                record(5, x_px=2.0),
                record(5, x_px=3.0),
                record(5, x_px=4.0),
            ]
        )
    )

    assert list(package.stream.x_px) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert np.all(np.diff(package.stream.t_ms) >= 0)


def test_coordinate_outside_the_frame_is_blanked(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0), record(1, x_px=5000.0), record(2)], with_video=True)
    )

    issue = one_issue(package.report, IssueCode.COORD_OUT_OF_FRAME)
    assert issue.count == 1
    assert issue.severity is Severity.ERROR
    # Both coordinates go, then the single-sample hole is interpolated back in each of them.
    assert len(issues_of(package.report, IssueCode.SHORT_GAP_INTERPOLATED)) == 2
    assert package.stream.x_px[1] == pytest.approx(401.0)
    assert package.stream.y_px[1] == pytest.approx(301.0)


def test_uninterpretable_angle_is_dropped(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0, angle_deg=200.0), record(1), record(2)]))

    issue = one_issue(package.report, IssueCode.ANGLE_UNREADABLE)
    assert issue.count == 1
    assert issue.severity is Severity.ERROR
    assert not np.isfinite(package.stream.angle_deg[0])
    assert not issues_of(package.report, IssueCode.ANGLE_FOLDED)


def test_angle_past_the_vertical_is_folded_not_clipped(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0, angle_deg=95.0), record(1)]))

    issue = one_issue(package.report, IssueCode.ANGLE_FOLDED)
    assert issue.count == 1
    assert issue.severity is Severity.WARNING
    assert "5.0 deg" in issue.detail
    assert package.stream.angle_deg[0] == pytest.approx(85.0)


def test_negative_distance_is_dropped(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0), record(1, dist_mm=-1.0), record(2)]))

    issue = one_issue(package.report, IssueCode.DISTANCE_NEGATIVE)
    assert issue.count == 1
    assert issue.severity is Severity.ERROR


def test_short_hole_is_interpolated_and_a_long_one_is_not(make_package: PackageBuilder) -> None:
    short = [record(0, dist_mm=1.0)]
    short += [record(index, dist_mm=None) for index in (1, 2)]
    short += [record(3, dist_mm=4.0)]
    package = load_package(make_package(short, name="short"))

    issue = one_issue(package.report, IssueCode.SHORT_GAP_INTERPOLATED)
    assert issue.count == 2
    assert issue.severity is Severity.WARNING
    assert package.stream.dist_mm[1] == pytest.approx(2.0)
    assert package.stream.dist_mm[2] == pytest.approx(3.0)

    long_hole = [record(0, dist_mm=1.0)]
    long_hole += [record(index, dist_mm=None) for index in range(1, 11)]
    long_hole += [record(11, dist_mm=4.0)]
    package = load_package(make_package(long_hole, name="long"))

    assert not issues_of(package.report, IssueCode.SHORT_GAP_INTERPOLATED)
    assert int(np.count_nonzero(~np.isfinite(package.stream.dist_mm))) == 10


def test_holes_at_the_edges_are_never_interpolated(make_package: PackageBuilder) -> None:
    records = [
        record(0, dist_mm=None),
        record(1, dist_mm=2.0),
        record(2, dist_mm=3.0),
        record(3, dist_mm=None),
    ]
    package = load_package(make_package(records), max_interpolated_samples=100)

    assert not issues_of(package.report, IssueCode.SHORT_GAP_INTERPOLATED)
    assert not np.isfinite(package.stream.dist_mm[0])
    assert not np.isfinite(package.stream.dist_mm[-1])


def test_single_record_package_loads(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0)]))

    assert len(package.stream) == 1
    assert codes(package.report) == set()


def test_empty_metrics_file_is_fatal(make_package: PackageBuilder) -> None:
    with pytest.raises(PackageLoadError, match="No usable metric records"):
        load_package(make_package([]))


def test_missing_meta_is_fatal(make_package: PackageBuilder) -> None:
    with pytest.raises(PackageLoadError, match="metadata not found"):
        load_package(make_package([record(0)], with_meta=False))


def test_missing_calibration_field_is_fatal(make_package: PackageBuilder) -> None:
    with pytest.raises(PackageLoadError, match="px_per_mm"):
        load_package(make_package([record(0)], drop_meta=["px_per_mm"]))


def test_missing_package_directory_is_fatal(tmp_path: Path) -> None:
    with pytest.raises(PackageLoadError, match="directory not found"):
        load_package(tmp_path / "nowhere")


def test_unknown_package_type_is_a_warning_not_a_failure(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0)], meta_overrides={"package_type": "calibration"})
    )

    issue = one_issue(package.report, IssueCode.UNEXPECTED_PACKAGE_TYPE)
    assert issue.severity is Severity.WARNING
    assert "calibration" in issue.detail
    assert IssueCode.BAD_TYPE not in codes(package.report)
    assert not package.report.has_errors


def test_metrics_before_the_first_video_frame_are_flagged(make_package: PackageBuilder) -> None:
    package = load_package(
        make_package([record(0), record(1)], meta_overrides={"video_start_ts_ms": T0 + 500})
    )

    issue = one_issue(package.report, IssueCode.TIME_BEFORE_VIDEO_START)
    assert issue.severity is Severity.WARNING
    assert "500 ms" in issue.detail


def test_metrics_starting_after_the_video_are_normal(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0), record(1)]))

    assert not issues_of(package.report, IssueCode.TIME_BEFORE_VIDEO_START)


def test_missing_video_is_a_warning_not_an_error(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0)], with_video=False))

    issue = one_issue(package.report, IssueCode.VIDEO_FILE_MISSING)
    assert issue.severity is Severity.WARNING
    assert not package.report.has_errors


def test_render_text_is_readable_when_nothing_is_wrong(make_package: PackageBuilder) -> None:
    package = load_package(make_package([record(0), record(1)]))
    rendered = package.report.render_text()

    assert "No issues found." in rendered
    assert "Lines read: 2" in rendered
