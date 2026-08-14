"""Gridding and Ghost comparison against the complete data kit.

The kit ships outside the repository, so these tests skip when it is not present. They are
the check that the choices made on synthetic passes survive real recordings: the tail cell of
a 192.129244 mm seam, the two cells of ``attempt_02`` that have coordinates but no angle, and
the speed of a stretch that was welded three times.

No tolerance is read here either. The tables below are measurements of the kit, not of what
counts as good welding; scoring is the layer that compares them against ``exercise.json``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from weldtrainer.domain.geometry import Calibration, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, compare_to_ghost, grid_pass
from weldtrainer.domain.loader import load_exercise, load_package

SEAM_LENGTH_MM = 192.129244
CELL_COUNT = 193
TAIL_WIDTH_MM = 0.129244
TAIL_CELL = 192

PACKAGES = ("ghost_01", "attempt_01", "attempt_02")


def kit_grid(kit_dir: Path) -> SeamGrid:
    """Build the grid over the seam of the kit exercise.

    Args:
        kit_dir: The kit directory.

    Returns:
        The grid at the default 1 mm step.
    """
    return SeamGrid.over(
        Seam.from_polyline(load_exercise(kit_dir / "exercise.json").seam_polyline_mm)
    )


def gridded_package(kit_dir: Path, name: str) -> GriddedPass:
    """Load one package of the kit, project it and reduce it onto the grid.

    Args:
        kit_dir: The kit directory.
        name: Package directory name.

    Returns:
        The gridded pass.
    """
    exercise = load_exercise(kit_dir / "exercise.json")
    seam = Seam.from_polyline(exercise.seam_polyline_mm)
    package = load_package(kit_dir / name)
    calibration = Calibration.from_meta(package.meta)
    x_mm, y_mm = calibration.to_mm(package.stream.x_px, package.stream.y_px)
    projection = project_to_seam(x_mm, y_mm, seam)
    return grid_pass(projection, package.stream, SeamGrid.over(seam))


def test_the_kit_seam_is_split_into_full_cells_plus_a_narrow_tail(kit_dir: Path) -> None:
    grid = kit_grid(kit_dir)

    assert len(grid) == CELL_COUNT
    assert grid.width_mm[0] == pytest.approx(1.0)
    assert grid.width_mm[TAIL_CELL] == pytest.approx(TAIL_WIDTH_MM, abs=1e-6)
    assert float(grid.width_mm.sum()) == pytest.approx(SEAM_LENGTH_MM, abs=1e-6)
    assert grid.edges_mm[0] == 0.0
    assert grid.edges_mm[-1] == pytest.approx(SEAM_LENGTH_MM, abs=1e-6)


@pytest.mark.parametrize(
    ("name", "covered_cells", "coverage_percent", "speed_p50", "speed_p95", "without_angle"),
    [
        ("ghost_01", 192, 99.9327, 3.5714, 4.0000, 0),
        ("attempt_01", 193, 100.0000, 3.0303, 4.5455, 0),
        ("attempt_02", 193, 100.0000, 3.7037, 4.5455, 2),
    ],
)
def test_each_package_covers_the_measured_share_of_the_seam(
    kit_dir: Path,
    name: str,
    covered_cells: int,
    coverage_percent: float,
    speed_p50: float,
    speed_p95: float,
    without_angle: int,
) -> None:
    gridded = gridded_package(kit_dir, name)

    positioned = gridded.covered("d_mm")
    speeds = gridded.speed_mm_s[gridded.covered("speed_mm_s")]

    assert int(positioned.sum()) == covered_cells
    assert gridded.coverage("d_mm") * 100.0 == pytest.approx(coverage_percent, abs=1e-4)
    assert float(np.percentile(speeds, 50)) == pytest.approx(speed_p50, abs=1e-3)
    assert float(np.percentile(speeds, 95)) == pytest.approx(speed_p95, abs=1e-3)
    # Cells that have a position but no angle and no distance: both sensors drop out
    # together, so the two counts are the same number.
    assert int(np.sum(positioned & ~gridded.covered("angle_deg"))) == without_angle
    assert int(np.sum(positioned & ~gridded.covered("dist_mm"))) == without_angle


@pytest.mark.parametrize(
    ("name", "flagged_cells", "speed_coverage_percent"),
    [
        ("ghost_01", [], 99.9327),
        ("attempt_01", [], 100.0000),
        ("attempt_02", [40], 99.4795),
    ],
)
def test_only_the_cell_crossed_inside_the_dropout_is_flagged(
    kit_dir: Path, name: str, flagged_cells: list[int], speed_coverage_percent: float
) -> None:
    # attempt_01 retreats 12.6 mm and comes back, but does it smoothly and without skipping a
    # cell, so a backtrack is not a dropout; ghost_01 has no holes at all.
    gridded = gridded_package(kit_dir, name)

    assert np.flatnonzero(gridded.traversed_unsampled).tolist() == flagged_cells
    assert gridded.coverage("speed_mm_s") * 100.0 == pytest.approx(
        speed_coverage_percent, abs=1e-4
    )


def test_the_cell_attempt_02_crossed_during_the_stream_gap_keeps_everything_but_its_speed(
    kit_dir: Path,
) -> None:
    # The stream stops for 490 ms between s = 39.65 (cell 39) and s = 41.75 (cell 41). The
    # single sample sitting in cell 40 is a noise excursion from before the gap; its 10 ms
    # would have reported a 100 mm/s crossing of a cell whose exercise allows 4.0 mm/s.
    gridded = gridded_package(kit_dir, "attempt_02")
    cell = 40

    assert gridded.traversed_unsampled[cell]
    assert np.isnan(gridded.speed_mm_s[cell])
    assert int(gridded.sample_count[cell]) == 1
    assert float(gridded.dwell_ms[cell]) == pytest.approx(10.0)
    fabricated = gridded.grid.width_mm[cell] / (gridded.dwell_ms[cell] / 1000.0)
    assert float(fabricated) == pytest.approx(100.0, abs=1e-6)
    # The measurement that cell really has survives; only the duration was fiction.
    assert gridded.covered("d_mm")[cell]
    assert gridded.covered("angle_deg")[cell]
    assert gridded.covered("dist_mm")[cell]
    assert not gridded.covered("speed_mm_s")[cell]


def test_the_ghost_stops_short_of_the_tail_cell(kit_dir: Path) -> None:
    # The instructor's pass ends at s = 191.92, so the last 0.129 mm of the seam is the one
    # cell of the kit that the reference never reaches.
    gridded = gridded_package(kit_dir, "ghost_01")

    uncovered = np.flatnonzero(~gridded.covered("d_mm"))

    assert uncovered.tolist() == [TAIL_CELL]
    assert gridded.sample_count[TAIL_CELL] == 0
    assert np.isnan(gridded.speed_mm_s[TAIL_CELL])


@pytest.mark.parametrize(
    ("cell", "samples", "dwell_ms", "speed_mm_s"),
    [(60, 29, 290.0, 3.4483), (112, 99, 990.0, 1.0101)],
)
def test_speed_from_dwell_time_separates_a_single_pass_from_a_triple_one(
    kit_dir: Path, cell: int, samples: int, dwell_ms: float, speed_mm_s: float
) -> None:
    # Cell 60 was welded once and cell 112 three times, because of the 12.6 mm backtrack in
    # this attempt. Three times the dwell is a third of the speed — which is the physical
    # reading too: that millimetre of seam really did take 990 ms of heat.
    gridded = gridded_package(kit_dir, "attempt_01")

    assert int(gridded.sample_count[cell]) == samples
    assert float(gridded.dwell_ms[cell]) == pytest.approx(dwell_ms, abs=1e-3)
    assert float(gridded.speed_mm_s[cell]) == pytest.approx(speed_mm_s, abs=1e-3)


@pytest.mark.parametrize(
    ("name", "d_min", "d_max"),
    [
        ("ghost_01", -0.9213, 0.9795),
        ("attempt_01", -1.9983, 4.3038),
        ("attempt_02", -1.6732, 1.5408),
    ],
)
def test_the_per_cell_deviation_stays_within_the_measured_envelope(
    kit_dir: Path, name: str, d_min: float, d_max: float
) -> None:
    gridded = gridded_package(kit_dir, name)

    known = gridded.d_mm[gridded.covered("d_mm")]

    assert float(known.min()) == pytest.approx(d_min, abs=1e-3)
    assert float(known.max()) == pytest.approx(d_max, abs=1e-3)


@pytest.mark.parametrize("name", PACKAGES)
def test_the_dwell_of_a_kit_package_totals_its_recording_duration(
    kit_dir: Path, name: str
) -> None:
    # Every sample of every kit package has a finite position, so nothing is left out of the
    # cells and the halved end intervals have to add up exactly.
    package = load_package(kit_dir / name)
    gridded = gridded_package(kit_dir, name)

    duration_ms = float(package.stream.t_ms[-1] - package.stream.t_ms[0])
    assert float(gridded.dwell_ms.sum()) == pytest.approx(duration_ms, abs=1e-6)
    assert int(gridded.sample_count.sum()) == len(package.stream)


def test_an_attempt_compares_against_the_ghost_over_the_whole_grid(kit_dir: Path) -> None:
    attempt = gridded_package(kit_dir, "attempt_01")
    ghost = gridded_package(kit_dir, "ghost_01")

    comparison = compare_to_ghost(attempt, ghost)

    for field in ("d_mm", "delta_angle_deg", "delta_dist_mm", "delta_speed_mm_s"):
        assert getattr(comparison, field).shape == (CELL_COUNT,)
    assert len(comparison) == CELL_COUNT
    assert comparison.d_mm == pytest.approx(attempt.d_mm, nan_ok=True)
    # The ghost has no data in the tail cell, so every difference there is unknown, while the
    # attempt's own deviation survives.
    assert np.isnan(comparison.delta_angle_deg[TAIL_CELL])
    assert np.isfinite(comparison.d_mm[TAIL_CELL])


def test_the_angle_delta_is_unknown_exactly_where_either_side_lacks_an_angle(
    kit_dir: Path,
) -> None:
    attempt = gridded_package(kit_dir, "attempt_02")
    ghost = gridded_package(kit_dir, "ghost_01")

    comparison = compare_to_ghost(attempt, ghost)

    missing = np.flatnonzero(~comparison.both_covered("angle_deg"))
    attempt_missing = np.flatnonzero(~attempt.covered("angle_deg"))

    # Two cells lost to the attempt's sensor dropout, one to the ghost stopping short.
    assert missing.tolist() == [*attempt_missing.tolist(), TAIL_CELL]
    assert attempt_missing.size == 2
    assert np.isnan(comparison.delta_angle_deg[missing]).all()
    assert np.isfinite(comparison.delta_angle_deg[comparison.both_covered("angle_deg")]).all()


def test_gridding_two_different_exercises_together_is_rejected(kit_dir: Path) -> None:
    attempt = gridded_package(kit_dir, "attempt_01")
    shorter = Seam.from_polyline([(0.0, 0.0), (100.0, 0.0)])
    package = load_package(kit_dir / "ghost_01")
    empty_projection = project_to_seam(
        np.full(len(package.stream), np.nan), np.full(len(package.stream), np.nan), shorter
    )
    ghost = grid_pass(empty_projection, package.stream, SeamGrid.over(shorter))

    with pytest.raises(ValueError, match="different grids"):
        compare_to_ghost(attempt, ghost)
