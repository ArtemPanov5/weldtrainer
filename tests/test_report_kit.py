"""The report on the complete data kit, which ships outside the repository.

These tests skip when the kit is not present. They check the two things synthetic data cannot:
that the page survives the real streams — holes in the angle and the rangefinder of
``attempt_02``, a cell with no speed at all — and that the worst segments found on a real pass
account for exactly the length the score docked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from weldtrainer.domain.geometry import Calibration, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, compare_to_ghost, grid_pass
from weldtrainer.domain.loader import load_exercise, load_package
from weldtrainer.domain.models import Exercise, LoadedPackage
from weldtrainer.domain.report import render_report, worst_segments
from weldtrainer.domain.scoring import PARAMETER_NAMES, score_pass

PACKAGES = ("ghost_01", "attempt_01", "attempt_02")

MINIMUM_PAGE_BYTES = 10 * 1024
"""A page carrying four curves of 193 cells cannot be smaller than this; an empty figure is."""


def kit_exercise(kit_dir: Path) -> Exercise:
    """Load the exercise of the kit.

    Args:
        kit_dir: The kit directory.

    Returns:
        The parsed ``exercise.json``.
    """
    return load_exercise(kit_dir / "exercise.json")


def gridded_package(kit_dir: Path, name: str) -> tuple[LoadedPackage, GriddedPass]:
    """Load one package of the kit, project it and reduce it onto the grid.

    Args:
        kit_dir: The kit directory.
        name: Package directory name.

    Returns:
        The loaded package and the pass on the grid.
    """
    seam = Seam.from_polyline(kit_exercise(kit_dir).seam_polyline_mm)
    package = load_package(kit_dir / name)
    x_mm, y_mm = Calibration.from_meta(package.meta).to_mm(
        package.stream.x_px, package.stream.y_px
    )
    projection = project_to_seam(x_mm, y_mm, seam)
    return package, grid_pass(projection, package.stream, SeamGrid.over(seam))


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_the_report_of_attempt_01_against_the_ghost_is_written(
    kit_dir: Path, tmp_path: Path, suffix: str
) -> None:
    exercise = kit_exercise(kit_dir)
    package, attempt = gridded_package(kit_dir, "attempt_01")
    _, ghost = gridded_package(kit_dir, "ghost_01")
    path = tmp_path / f"report{suffix}"

    render_report(
        path,
        package=package,
        exercise=exercise,
        gridded=attempt,
        score=score_pass(attempt, exercise),
        comparison=compare_to_ghost(attempt, ghost),
    )

    assert path.stat().st_size > MINIMUM_PAGE_BYTES


def test_the_delta_report_of_attempt_02_is_written(kit_dir: Path, tmp_path: Path) -> None:
    # attempt_02 is the pass with holes: two cells with no angle and no distance, one with no
    # speed. In delta mode those holes are wider still, since a difference needs both sides.
    exercise = kit_exercise(kit_dir)
    package, attempt = gridded_package(kit_dir, "attempt_02")
    _, ghost = gridded_package(kit_dir, "ghost_01")
    path = tmp_path / "report.pdf"

    render_report(
        path,
        package=package,
        exercise=exercise,
        gridded=attempt,
        score=score_pass(attempt, exercise),
        comparison=compare_to_ghost(attempt, ghost),
        deltas=True,
    )

    assert path.stat().st_size > MINIMUM_PAGE_BYTES


@pytest.mark.parametrize("name", PACKAGES)
def test_the_report_of_every_kit_package_is_written_without_a_ghost(
    kit_dir: Path, tmp_path: Path, name: str
) -> None:
    exercise = kit_exercise(kit_dir)
    package, gridded = gridded_package(kit_dir, name)
    path = tmp_path / f"{name}.pdf"

    render_report(
        path,
        package=package,
        exercise=exercise,
        gridded=gridded,
        score=score_pass(gridded, exercise),
    )

    assert path.stat().st_size > MINIMUM_PAGE_BYTES


def test_attempt_01_has_worst_segments(kit_dir: Path) -> None:
    exercise = kit_exercise(kit_dir)
    _, gridded = gridded_package(kit_dir, "attempt_01")

    segments = worst_segments(gridded, exercise)

    assert segments
    assert len(segments) == 3
    assert segments[0].length_mm <= gridded.grid.length_mm
    assert 0.0 <= segments[0].s_from_mm < segments[0].s_to_mm <= gridded.grid.length_mm


def test_the_worst_segments_of_attempt_01_are_the_two_slow_stretches(kit_dir: Path) -> None:
    exercise = kit_exercise(kit_dir)
    _, gridded = gridded_package(kit_dir, "attempt_01")

    segments = worst_segments(gridded, exercise)

    assert [(s.s_from_mm, s.s_to_mm, s.failing) for s in segments] == [
        (80.0, 93.0, ("speed",)),
        (107.0, 120.0, ("speed",)),
        (59.0, 70.0, ("angle",)),
    ]


@pytest.mark.parametrize("name", PACKAGES)
def test_the_segments_account_for_the_length_the_score_docked(kit_dir: Path, name: str) -> None:
    # Two independent counts of the same cells: the length the score docked per parameter, and
    # the length these segments attribute to it. A segment is one stretch however many
    # parameters fail inside it, so the two agree as bounds rather than as one number — the
    # union of the failures cannot be shorter than the worst single parameter, nor longer than
    # all of them added up.
    exercise = kit_exercise(kit_dir)
    _, gridded = gridded_package(kit_dir, name)
    score = score_pass(gridded, exercise)
    segments = worst_segments(gridded, exercise, limit=len(gridded))
    shortfall = {
        parameter: score.by_name(parameter).covered_mm - score.by_name(parameter).in_range_mm
        for parameter in PARAMETER_NAMES
    }

    covered = sum(segment.length_mm for segment in segments)
    assert covered >= max(shortfall.values()) - 1e-9
    assert covered <= sum(shortfall.values()) + 1e-9
    for parameter, docked in shortfall.items():
        listed = sum(
            segment.length_mm for segment in segments if parameter in segment.failing
        )
        assert listed >= docked - 1e-9


def test_ghost_01_is_clean_on_everything_but_speed(kit_dir: Path) -> None:
    exercise = kit_exercise(kit_dir)
    _, gridded = gridded_package(kit_dir, "ghost_01")

    segments = worst_segments(gridded, exercise, limit=len(gridded))

    assert segments
    assert {name for segment in segments for name in segment.failing} == {"speed"}


def test_an_exercise_that_weights_nothing_but_trajectory_finds_no_segment(
    kit_dir: Path,
) -> None:
    # ghost_01 is inside the corridor end to end, so once the config stops weighting the
    # other three parameters there is nothing left to fail — the empty case, on real data.
    exercise = kit_exercise(kit_dir)
    _, gridded = gridded_package(kit_dir, "ghost_01")
    trajectory_only = exercise.model_copy(update={"weights": {"trajectory": 1.0}})

    assert worst_segments(gridded, trajectory_only) == ()


def test_the_report_of_a_clean_pass_still_has_a_page(kit_dir: Path, tmp_path: Path) -> None:
    exercise = kit_exercise(kit_dir)
    package, gridded = gridded_package(kit_dir, "ghost_01")
    trajectory_only = exercise.model_copy(update={"weights": {"trajectory": 1.0}})
    path = tmp_path / "clean.pdf"

    render_report(
        path,
        package=package,
        exercise=trajectory_only,
        gridded=gridded,
        score=score_pass(gridded, trajectory_only),
    )

    assert path.stat().st_size > MINIMUM_PAGE_BYTES
