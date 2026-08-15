"""The report on hand-built passes, where every bad stretch is placed on purpose.

The exercise here is a fixture, not the kit's: a 10 mm seam of ten 1 mm cells, so a segment's
length in millimetres is also its length in cells and every expected number is exact. The
kit's own report lives in ``test_report_kit.py``.

Two things these tests defend. The segments must agree with the score — a cell counted as bad
here is a cell the score docked — and the page must survive the data the kit really contains:
a parameter with holes in it, and a parameter with no data at all.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from weldtrainer.domain.geometry import Seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, compare_to_ghost
from weldtrainer.domain.models import Exercise, LoadedPackage, MetricsStream, PackageMeta
from weldtrainer.domain.quality import QualityReport
from weldtrainer.domain.report import WorstSegment, render_report, worst_segments
from weldtrainer.domain.scoring import score_pass

SEAM_10 = [(0.0, 0.0), (10.0, 0.0)]
CELLS = 10

BASE_EXERCISE: dict[str, Any] = {
    "exercise_id": "ex-test-01",
    "title": "Straight seam, test fixture",
    "seam_polyline_mm": SEAM_10,
    "corridor_halfwidth_mm": 1.0,
    "angle_range_deg": [70.0, 85.0],
    "dist_range_mm": [2.0, 5.0],
    "speed_range_mm_s": [1.5, 4.0],
    "weights": {"trajectory": 0.4, "angle": 0.3, "distance": 0.2, "speed": 0.1},
    "score_rule": "share_of_length_in_range",
}

META: dict[str, Any] = {
    "package_type": "attempt",
    "attempt_id": "a-test-0001",
    "student_name": "Тестов Т.",
    "exercise_id": "ex-test-01",
    "recorded_at": "2026-06-30T14:02:11+03:00",
    "video_file": "video.mp4",
    "video_start_ts_ms": 1_000_000,
    "video_resolution": [1280, 720],
    "video_fps": 30,
    "px_per_mm": 4.0,
    "origin_px": [100, 100],
    "source_params": {"current_A": 90, "voltage_V": 23, "electrode_mm": 3.0},
}


def make_exercise(**overrides: Any) -> Exercise:
    """Build the fixture exercise, optionally with fields replaced.

    Args:
        **overrides: Fields to replace in the base configuration.

    Returns:
        The parsed exercise.
    """
    return Exercise.model_validate({**BASE_EXERCISE, **overrides})


def make_gridded(
    *,
    d_mm: float | np.ndarray = 0.0,
    angle_deg: float | np.ndarray = 75.0,
    dist_mm: float | np.ndarray = 3.0,
    speed_mm_s: float | np.ndarray = 2.0,
    polyline: list[tuple[float, float]] | None = None,
) -> GriddedPass:
    """Build a gridded pass with the per-cell values set by hand.

    The arrays are placed directly rather than gridded from a stream: these tests are about
    which cells are out of tolerance, and a hand-placed value says so without a simulated
    welder in between.

    Args:
        d_mm: Lateral deviation, one value per cell or one for all of them.
        angle_deg: Electrode angle, likewise.
        dist_mm: Distance to the workpiece, likewise.
        speed_mm_s: Travel speed, likewise.
        polyline: The seam to grid over; the fixture's 10 mm line by default.

    Returns:
        The gridded pass.
    """
    grid = SeamGrid.over(Seam.from_polyline(polyline or SEAM_10))
    count = len(grid)

    def spread(value: float | np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=np.float64), (count,)).astype(
            np.float64
        )

    return GriddedPass(
        grid=grid,
        d_mm=spread(d_mm),
        angle_deg=spread(angle_deg),
        dist_mm=spread(dist_mm),
        speed_mm_s=spread(speed_mm_s),
        sample_count=np.full(count, 5, dtype=np.int64),
        dwell_ms=np.full(count, 500.0, dtype=np.float64),
        traversed_unsampled=np.zeros(count, dtype=np.bool_),
    )


def per_cell(bad_cells: dict[int, float], good: float) -> np.ndarray:
    """Build a per-cell array that is good everywhere except in the named cells.

    Args:
        bad_cells: Cell index to the value it should carry.
        good: The value every other cell carries.

    Returns:
        A ``(10,)`` ``float64`` array.
    """
    array = np.full(CELLS, good, dtype=np.float64)
    for index, value in bad_cells.items():
        array[index] = value
    return array


def make_package() -> LoadedPackage:
    """Build a loaded package carrying just enough for the report header.

    Returns:
        The package; its stream is a stub, since the header only reports its length.
    """
    count = 50
    stream = MetricsStream(
        t_ms=np.arange(count, dtype=np.int64) * 10,
        x_px=np.zeros(count, dtype=np.float64),
        y_px=np.zeros(count, dtype=np.float64),
        angle_deg=np.full(count, 75.0, dtype=np.float64),
        dist_mm=np.full(count, 3.0, dtype=np.float64),
        valid=np.ones(count, dtype=np.bool_),
    )
    return LoadedPackage(
        path=Path("package"),
        meta=PackageMeta.model_validate(META),
        stream=stream,
        report=QualityReport(source=Path("package")),
    )


def render(path: Path, gridded: GriddedPass, exercise: Exercise, **kwargs: Any) -> None:
    """Render a report of a pass into ``path``.

    Args:
        path: Where to write the page.
        gridded: The pass on the grid.
        exercise: The parsed exercise.
        **kwargs: Passed through to :func:`~weldtrainer.domain.report.render_report`.
    """
    render_report(
        path,
        package=make_package(),
        exercise=exercise,
        gridded=gridded,
        score=score_pass(gridded, exercise),
        **kwargs,
    )


# --- worst_segments -------------------------------------------------------------------------


def test_one_bad_run_becomes_one_segment() -> None:
    gridded = make_gridded(angle_deg=per_cell({3: 40.0, 4: 40.0, 5: 40.0}, 75.0))

    segments = worst_segments(gridded, make_exercise())

    assert segments == (
        WorstSegment(s_from_mm=3.0, s_to_mm=6.0, length_mm=3.0, failing=("angle",)),
    )


def test_runs_split_by_good_cells_become_separate_segments() -> None:
    gridded = make_gridded(angle_deg=per_cell({1: 40.0, 2: 40.0, 6: 40.0, 7: 40.0}, 75.0))

    segments = worst_segments(gridded, make_exercise())

    assert [(segment.s_from_mm, segment.s_to_mm) for segment in segments] == [
        (1.0, 3.0),
        (6.0, 8.0),
    ]


def test_a_single_good_cell_is_enough_to_split_a_run() -> None:
    gridded = make_gridded(angle_deg=per_cell({1: 40.0, 3: 40.0}, 75.0))

    segments = worst_segments(gridded, make_exercise())

    assert len(segments) == 2
    assert all(segment.length_mm == 1.0 for segment in segments)


def test_segments_are_ranked_by_length() -> None:
    gridded = make_gridded(
        angle_deg=per_cell({0: 40.0, 3: 40.0, 4: 40.0, 5: 40.0, 8: 40.0, 9: 40.0}, 75.0)
    )

    segments = worst_segments(gridded, make_exercise())

    assert [segment.length_mm for segment in segments] == [3.0, 2.0, 1.0]


def test_a_length_tie_is_broken_by_the_number_of_failing_parameters() -> None:
    gridded = make_gridded(
        angle_deg=per_cell({2: 40.0, 7: 40.0}, 75.0),
        dist_mm=per_cell({7: 40.0}, 3.0),
    )

    segments = worst_segments(gridded, make_exercise())

    assert [segment.failing for segment in segments] == [("angle", "distance"), ("angle",)]


def test_the_limit_caps_the_number_of_segments() -> None:
    gridded = make_gridded(angle_deg=per_cell({1: 40.0, 3: 40.0, 5: 40.0, 7: 40.0}, 75.0))

    assert len(worst_segments(gridded, make_exercise())) == 3
    assert len(worst_segments(gridded, make_exercise(), limit=2)) == 2
    assert len(worst_segments(gridded, make_exercise(), limit=10)) == 4


def test_a_limit_of_zero_returns_nothing() -> None:
    gridded = make_gridded(angle_deg=per_cell({1: 40.0}, 75.0))

    assert worst_segments(gridded, make_exercise(), limit=0) == ()


def test_a_clean_pass_has_no_segments() -> None:
    assert worst_segments(make_gridded(), make_exercise()) == ()


def test_an_unweighted_parameter_creates_no_segment() -> None:
    gridded = make_gridded(angle_deg=per_cell({4: 40.0}, 75.0))
    weights = {"trajectory": 0.5, "angle": 0.0, "distance": 0.3, "speed": 0.2}

    assert worst_segments(gridded, make_exercise(weights=weights)) == ()
    # The same cell, with the same values, once the config weights the angle again.
    assert len(worst_segments(gridded, make_exercise())) == 1


def test_a_parameter_missing_from_the_weights_creates_no_segment() -> None:
    gridded = make_gridded(angle_deg=per_cell({4: 40.0}, 75.0))
    weights = {"trajectory": 0.5, "distance": 0.3, "speed": 0.2}

    assert worst_segments(gridded, make_exercise(weights=weights)) == ()


def test_a_cell_without_data_is_not_a_violation() -> None:
    gridded = make_gridded(angle_deg=per_cell({4: np.nan, 5: np.nan}, 75.0))

    assert worst_segments(gridded, make_exercise()) == ()


def test_a_segment_lists_every_parameter_that_fails_in_it() -> None:
    gridded = make_gridded(
        d_mm=per_cell({2: 9.0}, 0.0),
        angle_deg=per_cell({3: 40.0}, 75.0),
        speed_mm_s=per_cell({2: 99.0}, 2.0),
    )

    segments = worst_segments(gridded, make_exercise())

    assert segments[0].failing == ("trajectory", "angle", "speed")


def test_a_segment_spanning_the_whole_seam_is_the_whole_seam() -> None:
    gridded = make_gridded(angle_deg=40.0)

    segment = worst_segments(gridded, make_exercise())[0]

    assert (segment.s_from_mm, segment.s_to_mm, segment.length_mm) == (0.0, 10.0, 10.0)


def test_the_segments_agree_with_the_score() -> None:
    # The share of length the score docks and the length these segments cover are two ways of
    # counting the same cells; if they ever disagree, one of them is wrong.
    exercise = make_exercise()
    gridded = make_gridded(angle_deg=per_cell({1: 40.0, 2: 40.0, 6: 40.0}, 75.0))

    covered = sum(segment.length_mm for segment in worst_segments(gridded, exercise, limit=10))
    angle = score_pass(gridded, exercise).by_name("angle")

    assert covered == pytest.approx(angle.covered_mm - angle.in_range_mm)


def test_a_tail_cell_narrower_than_the_step_contributes_its_own_width() -> None:
    polyline = [(0.0, 0.0), (10.5, 0.0)]
    gridded = make_gridded(polyline=polyline)
    gridded.angle_deg[-1] = 40.0

    segment = worst_segments(gridded, make_exercise(seam_polyline_mm=polyline))[0]

    assert segment.length_mm == pytest.approx(0.5)
    assert segment.s_to_mm == pytest.approx(10.5)


# --- render_report --------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_the_report_writes_a_file_in_both_formats(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"report{suffix}"

    render(path, make_gridded(), make_exercise())

    assert path.is_file()
    assert path.stat().st_size > 0


def test_the_report_writes_a_file_without_a_ghost(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"

    render(path, make_gridded(angle_deg=per_cell({4: 40.0}, 75.0)), make_exercise())

    assert path.stat().st_size > 0


def test_the_report_writes_a_file_with_a_ghost(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"
    exercise = make_exercise()
    attempt = make_gridded(angle_deg=per_cell({4: 40.0}, 75.0))

    render(
        path,
        attempt,
        exercise,
        comparison=compare_to_ghost(attempt, make_gridded(angle_deg=78.0)),
    )

    assert path.stat().st_size > 0


def test_the_report_writes_a_file_with_deltas(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"
    exercise = make_exercise()
    attempt = make_gridded(angle_deg=per_cell({4: 40.0}, 75.0))

    render(
        path,
        attempt,
        exercise,
        comparison=compare_to_ghost(attempt, make_gridded(angle_deg=78.0)),
        deltas=True,
    )

    assert path.stat().st_size > 0


def test_deltas_without_a_ghost_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"

    render(path, make_gridded(), make_exercise(), deltas=True)

    assert path.stat().st_size > 0


def test_the_report_survives_a_parameter_with_no_data_at_all(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"

    render(path, make_gridded(angle_deg=np.nan), make_exercise())

    assert path.stat().st_size > 0


def test_the_report_survives_a_parameter_with_no_data_in_delta_mode(tmp_path: Path) -> None:
    # The harder half of the same case: in delta mode three of the four panels have no
    # tolerance band, so an all-NaN parameter leaves the panel with nothing finite at all.
    path = tmp_path / "report.pdf"
    exercise = make_exercise()
    attempt = make_gridded(angle_deg=np.nan)

    render(
        path,
        attempt,
        exercise,
        comparison=compare_to_ghost(attempt, make_gridded(angle_deg=np.nan)),
        deltas=True,
    )

    assert path.stat().st_size > 0


def test_the_report_survives_a_pass_with_no_data_anywhere(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"

    render(
        path,
        make_gridded(d_mm=np.nan, angle_deg=np.nan, dist_mm=np.nan, speed_mm_s=np.nan),
        make_exercise(),
    )

    assert path.stat().st_size > 0


def test_a_comparison_on_another_grid_is_rejected(tmp_path: Path) -> None:
    exercise = make_exercise()
    attempt = make_gridded()
    other = make_gridded(polyline=[(0.0, 0.0), (20.0, 0.0)])
    comparison = compare_to_ghost(other, other)

    with pytest.raises(ValueError, match="different grid"):
        render(tmp_path / "report.pdf", attempt, exercise, comparison=comparison)


def test_an_unwritable_path_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        render(tmp_path / "missing" / "report.pdf", make_gridded(), make_exercise())


def test_the_report_reads_its_bounds_from_the_config(tmp_path: Path) -> None:
    # The acceptance criterion of §6 as it applies to this module: the same pass, two configs,
    # two different pages. Compared by size rather than by pixels — the point is only that the
    # page followed the file, and a widened band moves the axis limits and the segment list.
    gridded = make_gridded(angle_deg=per_cell({4: 40.0, 5: 40.0}, 75.0))
    strict = tmp_path / "strict.pdf"
    lax = tmp_path / "lax.pdf"

    render(strict, gridded, make_exercise())
    render(lax, gridded, make_exercise(angle_range_deg=[30.0, 90.0]))

    assert worst_segments(gridded, make_exercise())
    assert worst_segments(gridded, make_exercise(angle_range_deg=[30.0, 90.0])) == ()
    assert strict.read_bytes() != lax.read_bytes()


def test_the_report_imports_without_pyside6() -> None:
    # matplotlib is a computing library here, not a UI one; the report must build on the same
    # machine as the rest of the domain, display or no display.
    script = (
        "import sys;"
        "sys.modules['PySide6'] = None;"
        "import weldtrainer.domain.report;"
        "assert not [m for m in sys.modules if m.startswith('PySide6.')]"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
