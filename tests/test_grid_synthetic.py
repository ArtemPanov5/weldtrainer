"""Grid tests on hand-built passes, where every expected value is known exactly.

These pin down what the kit cannot show: that the tail cell of a seam whose length is not a
multiple of the step survives, that a cell visited twice accumulates twice the dwell time,
that a sensor dropout costs one field its coverage and not the others, and that the Ghost
comparison keeps ``d`` as a deviation instead of turning it into a difference.

The passes below run along a horizontal seam, so the electrode's x coordinate *is* its ``s``
and every cell boundary can be reasoned about by hand. Pixels equal millimetres in these
streams: nothing here converts between the two, the projection is fed the millimetres
directly, and the pixel arrays only exist because a stream must carry them.
"""

from __future__ import annotations

import numpy as np
import pytest

from weldtrainer.domain.geometry import Projection, Seam, project_to_seam
from weldtrainer.domain.grid import (
    DEFAULT_GRID_STEP_MM,
    GriddedPass,
    SeamGrid,
    compare_to_ghost,
    grid_pass,
)
from weldtrainer.domain.models import MetricsStream

STRAIGHT_10 = ((0.0, 0.0), (10.0, 0.0))
STRAIGHT_10_5 = ((0.0, 0.0), (10.5, 0.0))
STRAIGHT_0_4 = ((0.0, 0.0), (0.4, 0.0))
STRAIGHT_12 = ((0.0, 0.0), (12.0, 0.0))

SAMPLE_STEP_MS = 10
SAMPLES_PER_MM = 50
"""Sampling density of the synthetic passes: 50 samples per millimetre at 10 ms each is a
travel speed of exactly 2 mm/s, and every millimetre boundary falls on a sample."""


def ramp(start_mm: float, stop_mm: float) -> np.ndarray:
    """Return positions from ``start_mm`` to ``stop_mm`` inclusive, 50 per millimetre.

    Built by dividing integers rather than by accumulating a step, so that whole millimetres
    land on exactly representable values and the cell a sample belongs to is unambiguous.

    Args:
        start_mm: First position, in millimetres.
        stop_mm: Last position, in millimetres; may be below ``start_mm``.

    Returns:
        A ``float64`` array of positions.
    """
    steps = int(round(abs(stop_mm - start_mm) * SAMPLES_PER_MM))
    direction = 1.0 if stop_mm >= start_mm else -1.0
    return start_mm + direction * np.arange(steps + 1, dtype=np.float64) / SAMPLES_PER_MM


def make_pass(
    x_mm: np.ndarray,
    *,
    seam: Seam,
    y_mm: np.ndarray | float = 0.0,
    angle_deg: np.ndarray | float = 75.0,
    dist_mm: np.ndarray | float = 3.0,
    step_ms: int = SAMPLE_STEP_MS,
) -> tuple[Projection, MetricsStream]:
    """Build a projected pass along a seam from its x coordinates.

    Args:
        x_mm: Electrode positions along the seam, in millimetres.
        seam: The seam to project onto.
        y_mm: Lateral offset, scalar or per sample.
        angle_deg: Electrode angle, scalar or per sample.
        dist_mm: Distance to the workpiece, scalar or per sample.
        step_ms: Interval between samples.

    Returns:
        The projection and the metrics stream of that pass.
    """
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.broadcast_to(np.asarray(y_mm, dtype=np.float64), x.shape).astype(np.float64)
    stream = MetricsStream(
        t_ms=(np.arange(x.shape[0], dtype=np.int64) * step_ms),
        x_px=x.copy(),
        y_px=y.copy(),
        angle_deg=np.broadcast_to(
            np.asarray(angle_deg, dtype=np.float64), x.shape
        ).astype(np.float64),
        dist_mm=np.broadcast_to(np.asarray(dist_mm, dtype=np.float64), x.shape).astype(
            np.float64
        ),
        valid=np.ones(x.shape[0], dtype=np.bool_),
    )
    return project_to_seam(x, y, seam), stream


def uniform_pass(seam: Seam, grid: SeamGrid, **kwargs: object) -> GriddedPass:
    """Grid a pass that runs the full length of the seam at 2 mm/s.

    Args:
        seam: The seam to run along.
        grid: The grid to reduce onto.
        **kwargs: Passed through to :func:`make_pass`.

    Returns:
        The gridded pass.
    """
    projection, stream = make_pass(ramp(0.0, seam.length_mm), seam=seam, **kwargs)
    return grid_pass(projection, stream, grid)


# --- grid construction ------------------------------------------------------------------


def test_grid_over_a_seam_that_is_a_multiple_of_the_step_has_no_extra_empty_cell() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10))

    assert len(grid) == 10
    assert grid.width_mm == pytest.approx(np.full(10, 1.0))
    assert grid.edges_mm[0] == 0.0
    assert grid.edges_mm[-1] == pytest.approx(10.0)
    assert float(grid.width_mm.sum()) == pytest.approx(10.0, abs=1e-12)


def test_grid_over_a_seam_with_a_remainder_keeps_the_tail_as_a_narrow_cell() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10_5))

    assert len(grid) == 11
    assert grid.width_mm[:-1] == pytest.approx(np.full(10, 1.0))
    assert grid.width_mm[-1] == pytest.approx(0.5)
    assert grid.centres_mm[-1] == pytest.approx(10.25)
    assert float(grid.width_mm.sum()) == pytest.approx(10.5, abs=1e-12)


def test_grid_over_a_seam_shorter_than_one_step_is_a_single_cell() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_0_4))

    assert len(grid) == 1
    assert grid.width_mm[0] == pytest.approx(0.4)
    assert grid.edges_mm == pytest.approx([0.0, 0.4])
    assert float(grid.width_mm.sum()) == pytest.approx(0.4, abs=1e-12)


@pytest.mark.parametrize("polyline", [STRAIGHT_10, STRAIGHT_10_5, STRAIGHT_0_4])
def test_cell_widths_sum_to_the_seam_length(
    polyline: tuple[tuple[float, float], ...]
) -> None:
    # Scoring divides by this sum to get a share of length, so a dropped tail would quietly
    # rescale every score.
    seam = Seam.from_polyline(polyline)

    grid = SeamGrid.over(seam)

    assert float(grid.width_mm.sum()) == pytest.approx(seam.length_mm, abs=1e-12)
    assert grid.length_mm == pytest.approx(seam.length_mm)


def test_grid_centres_sit_halfway_between_the_edges() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10_5))

    assert grid.centres_mm == pytest.approx((grid.edges_mm[:-1] + grid.edges_mm[1:]) / 2.0)


@pytest.mark.parametrize("step_mm", [0.0, -1.0, float("nan")])
def test_grid_with_a_non_positive_step_is_rejected(step_mm: float) -> None:
    with pytest.raises(ValueError, match="step_mm"):
        SeamGrid.over(Seam.from_polyline(STRAIGHT_10), step_mm=step_mm)


def test_grid_step_defaults_to_the_one_millimetre_of_the_brief() -> None:
    seam = Seam.from_polyline(STRAIGHT_10_5)

    assert SeamGrid.over(seam).edges_mm == pytest.approx(
        SeamGrid.over(seam, step_mm=DEFAULT_GRID_STEP_MM).edges_mm
    )
    assert DEFAULT_GRID_STEP_MM == 1.0


# --- cell_of ----------------------------------------------------------------------------


def test_a_value_on_a_cell_boundary_belongs_to_the_cell_on_its_right() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10))

    cells = grid.cell_of(np.array([0.0, 0.999, 1.0, 1.001]))

    assert cells.tolist() == [0, 0, 1, 1]


def test_a_value_at_the_very_end_of_the_seam_stays_in_the_last_cell() -> None:
    # searchsorted would report K+1 for this one; without the upper clip it would index off
    # the end of every per-cell array.
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10_5))

    cells = grid.cell_of(np.array([10.5, 10.4]))

    assert cells.tolist() == [10, 10]
    assert len(grid) == 11


def test_cell_of_reports_minus_one_for_a_non_finite_distance() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10))

    cells = grid.cell_of(np.array([np.nan, 3.5, np.inf, -np.inf]))

    assert cells.tolist() == [-1, 3, -1, -1]
    assert cells.dtype == np.int64


def test_cell_of_clamps_distances_that_fall_outside_the_seam() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10))

    cells = grid.cell_of(np.array([-5.0, 15.0]))

    assert cells.tolist() == [0, 9]


# --- one pass on the grid ---------------------------------------------------------------


def test_a_pass_at_a_constant_speed_reports_that_speed_in_every_full_cell() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)

    gridded = uniform_pass(seam, grid)

    # The first and last cells are excluded: their outermost sample owns only half an
    # interval, because there is no neighbour on the far side to share with.
    assert gridded.speed_mm_s[1:-1] == pytest.approx(2.0, abs=1e-9)
    assert gridded.sample_count[1:-1].tolist() == [SAMPLES_PER_MM] * 8


def test_dwell_totals_the_duration_of_the_recording() -> None:
    # Half intervals at both ends are what makes this exact: time is neither created by the
    # first sample nor lost by the last.
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(ramp(0.0, 10.0), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    duration_ms = float(stream.t_ms[-1] - stream.t_ms[0])
    assert float(gridded.dwell_ms.sum()) == pytest.approx(duration_ms, abs=1e-9)
    assert int(gridded.sample_count.sum()) == len(stream)


def test_a_cell_crossed_twice_holds_twice_the_dwell_and_half_the_speed() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    # Out to the far end and back to the middle: cells 5..9 are welded twice, cells 0..4 once,
    # both at the same instantaneous speed.
    there_and_back = np.concatenate([ramp(0.0, 10.0), ramp(10.0, 5.0)[1:]])
    projection, stream = make_pass(there_and_back, seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.sample_count[7] == 2 * gridded.sample_count[2]
    assert gridded.dwell_ms[7] == pytest.approx(2.0 * gridded.dwell_ms[2])
    assert gridded.speed_mm_s[7] == pytest.approx(gridded.speed_mm_s[2] / 2.0)
    assert gridded.speed_mm_s[2] == pytest.approx(2.0, abs=1e-9)
    assert gridded.speed_mm_s[7] == pytest.approx(1.0, abs=1e-9)


def test_a_cell_the_pass_never_reached_is_empty_and_uncovered() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(ramp(0.0, 5.0), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.sample_count[8] == 0
    assert gridded.dwell_ms[8] == 0.0
    assert np.isnan(
        [gridded.d_mm[8], gridded.angle_deg[8], gridded.dist_mm[8], gridded.speed_mm_s[8]]
    ).all()
    for field in ("d_mm", "angle_deg", "dist_mm", "speed_mm_s"):
        assert not gridded.covered(field)[8]


def test_a_cell_takes_the_median_of_every_sample_that_landed_in_it() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = ramp(0.0, 10.0)
    # A lateral offset that steps up by 1 mm per cell makes the expected median obvious.
    offsets = np.floor(np.minimum(positions, 9.999))
    projection, stream = make_pass(positions, seam=seam, y_mm=offsets)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.d_mm[:9] == pytest.approx(np.arange(9.0), abs=1e-9)


def test_a_cell_with_a_sensor_dropout_keeps_coordinates_and_loses_only_that_field() -> None:
    # The kit's attempt_02 has exactly this shape: 71 consecutive samples with a null angle
    # and a null distance while the camera keeps tracking, two whole cells inside the gap.
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = ramp(0.0, 10.0)
    angle = np.full(positions.shape[0], 75.0)
    angle[(positions >= 4.0) & (positions < 5.0)] = np.nan
    projection, stream = make_pass(positions, seam=seam, angle_deg=angle)

    gridded = grid_pass(projection, stream, grid)

    assert np.isnan(gridded.angle_deg[4])
    assert np.isfinite(gridded.d_mm[4])
    assert np.isfinite(gridded.speed_mm_s[4])
    assert np.isfinite(gridded.dist_mm[4])
    assert gridded.sample_count[4] == SAMPLES_PER_MM
    assert gridded.covered("d_mm")[4]
    assert not gridded.covered("angle_deg")[4]
    assert gridded.coverage("d_mm") == pytest.approx(1.0)
    assert gridded.coverage("angle_deg") == pytest.approx(0.9)


def test_a_partly_missing_field_still_yields_a_median_from_the_samples_that_have_it() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = ramp(0.0, 10.0)
    angle = np.full(positions.shape[0], 75.0)
    inside_cell_3 = (positions >= 3.0) & (positions < 4.0)
    angle[inside_cell_3 & (positions < 3.5)] = np.nan
    angle[inside_cell_3 & (positions >= 3.5)] = 81.0
    projection, stream = make_pass(positions, seam=seam, angle_deg=angle)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.angle_deg[3] == pytest.approx(81.0)
    assert gridded.covered("angle_deg")[3]


def test_coverage_weights_cells_by_width_rather_than_counting_them() -> None:
    seam = Seam.from_polyline(STRAIGHT_10_5)
    grid = SeamGrid.over(seam)
    # Everything but the 0.5 mm tail cell.
    projection, stream = make_pass(ramp(0.0, 9.98), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert len(grid) == 11
    assert int(gridded.covered("d_mm").sum()) == 10
    assert gridded.coverage("d_mm") == pytest.approx(10.0 / 10.5)
    assert gridded.coverage("d_mm") != pytest.approx(10.0 / 11.0)


def test_a_cell_whose_samples_share_one_timestamp_has_no_speed_rather_than_an_infinite_one(
) -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(ramp(0.0, 10.0), seam=seam, step_ms=0)

    gridded = grid_pass(projection, stream, grid)

    assert np.isnan(gridded.speed_mm_s).all()
    assert float(gridded.dwell_ms.sum()) == 0.0
    assert int(gridded.sample_count.sum()) == len(stream)
    assert np.isfinite(gridded.d_mm).all()


def test_a_stream_of_one_sample_is_gridded_without_a_speed_and_without_failing() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(np.array([4.5]), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.sample_count[4] == 1
    assert gridded.dwell_ms[4] == 0.0
    assert np.isnan(gridded.speed_mm_s[4])
    assert gridded.d_mm[4] == pytest.approx(0.0)
    assert gridded.covered("d_mm")[4]
    assert not gridded.covered("speed_mm_s")[4]


def test_a_pass_whose_coordinates_are_all_missing_leaves_every_cell_empty() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(np.full(20, np.nan), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert int(gridded.sample_count.sum()) == 0
    assert float(gridded.dwell_ms.sum()) == 0.0
    assert np.isnan(gridded.d_mm).all()
    assert np.isnan(gridded.speed_mm_s).all()
    assert not gridded.covered("angle_deg").any()
    assert gridded.coverage("d_mm") == pytest.approx(0.0)


def test_samples_with_no_position_are_left_out_of_the_cells_they_have_no_place_in() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = ramp(0.0, 10.0)
    positions[(positions >= 6.0) & (positions < 7.0)] = np.nan
    projection, stream = make_pass(positions, seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.sample_count[6] == 0
    # The dropped samples keep their share of the recording, so the dwell no longer adds up
    # to the duration — the missing millimetre is genuinely unaccounted for.
    assert float(gridded.dwell_ms.sum()) < float(stream.t_ms[-1] - stream.t_ms[0])


def test_gridding_a_projection_and_a_stream_of_different_lengths_is_rejected() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, _ = make_pass(ramp(0.0, 10.0), seam=seam)
    _, stream = make_pass(ramp(0.0, 5.0), seam=seam)

    with pytest.raises(ValueError, match="same length"):
        grid_pass(projection, stream, grid)


def test_gridded_arrays_carry_the_documented_dtypes() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)

    gridded = uniform_pass(seam, grid)

    for field in ("d_mm", "angle_deg", "dist_mm", "speed_mm_s", "dwell_ms"):
        assert getattr(gridded, field).dtype == np.float64
    assert gridded.sample_count.dtype == np.int64
    assert gridded.traversed_unsampled.dtype == np.bool_
    assert len(gridded) == len(grid) == 10


def test_a_gridded_pass_whose_arrays_do_not_match_the_grid_is_rejected() -> None:
    grid = SeamGrid.over(Seam.from_polyline(STRAIGHT_10))
    values = np.zeros(len(grid))

    with pytest.raises(ValueError, match="expected 10 to match the grid"):
        GriddedPass(
            grid=grid,
            d_mm=values,
            angle_deg=values,
            dist_mm=values,
            speed_mm_s=np.zeros(3),
            sample_count=np.zeros(len(grid), dtype=np.int64),
            dwell_ms=values,
            traversed_unsampled=np.zeros(len(grid), dtype=np.bool_),
        )


@pytest.mark.parametrize("method", ["covered", "coverage"])
def test_asking_about_a_field_that_does_not_exist_is_rejected(method: str) -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    gridded = uniform_pass(seam, SeamGrid.over(seam))

    with pytest.raises(ValueError, match="unknown field"):
        getattr(gridded, method)("no_such_field")


# --- cells crossed while the stream was down ---------------------------------------------


def test_a_cell_crossed_between_two_samples_is_flagged_and_loses_its_speed() -> None:
    # The shape of the kit's attempt_02: a noise excursion touches the cell once, the pass
    # falls back, and the real crossing happens while the stream is saying nothing. The one
    # sample left in the cell is 10 ms long, so dividing the width by it invents 100 mm/s.
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = np.concatenate([ramp(0.0, 5.4), [6.5, 5.4], ramp(7.5, 10.0)])
    projection, stream = make_pass(positions, seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert np.flatnonzero(gridded.traversed_unsampled).tolist() == [6]
    assert np.isnan(gridded.speed_mm_s[6])
    assert not gridded.covered("speed_mm_s")[6]
    # Only the dwell was fiction. The sample that did land there was measured, and so were
    # the neighbours the electrode crossed with the stream up.
    assert int(gridded.sample_count[6]) == 1
    assert float(gridded.dwell_ms[6]) == pytest.approx(SAMPLE_STEP_MS)
    assert gridded.d_mm[6] == pytest.approx(0.0)
    assert gridded.covered("d_mm")[6]
    assert np.isfinite(gridded.speed_mm_s[[5, 7]]).all()
    assert np.isfinite(gridded.d_mm[[5, 7]]).all()


def test_every_cell_between_two_non_adjacent_samples_is_flagged() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(
        np.concatenate([ramp(0.0, 5.5), ramp(9.5, 10.0)]), seam=seam
    )

    gridded = grid_pass(projection, stream, grid)

    assert np.flatnonzero(gridded.traversed_unsampled).tolist() == [6, 7, 8]
    assert np.isnan(gridded.speed_mm_s[[6, 7, 8]]).all()
    assert not gridded.covered("d_mm")[[6, 7, 8]].any()


def test_jitter_across_a_cell_boundary_flags_nothing() -> None:
    # Consecutive cell indices differ by 0 or 1 however much the coordinate rocks about
    # inside a cell, which is why the detector needs no threshold at all.
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    base = ramp(0.0, 10.0)
    jitter = np.where(np.arange(base.shape[0]) % 2 == 0, 0.02, -0.02)
    projection, stream = make_pass(base + jitter, seam=seam)

    gridded = grid_pass(projection, stream, grid)

    cells = grid.cell_of(projection.s_mm)
    assert int(np.abs(np.diff(cells)).max()) == 1
    assert not gridded.traversed_unsampled.any()
    assert np.isfinite(gridded.speed_mm_s).all()


def test_a_pass_that_never_leaves_one_cell_flags_nothing() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(np.full(20, 3.5), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert not gridded.traversed_unsampled.any()
    assert int(gridded.sample_count[3]) == 20


def test_a_pass_with_no_position_at_all_flags_nothing() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    projection, stream = make_pass(np.full(20, np.nan), seam=seam)

    gridded = grid_pass(projection, stream, grid)

    assert gridded.traversed_unsampled.shape == (10,)
    assert not gridded.traversed_unsampled.any()


# --- comparison against the ghost -------------------------------------------------------


def gridded_on(polyline: tuple[tuple[float, float], ...], **kwargs: object) -> GriddedPass:
    """Grid a full-length pass over the given seam.

    Args:
        polyline: The seam vertices.
        **kwargs: Passed through to :func:`make_pass`.

    Returns:
        The gridded pass.
    """
    seam = Seam.from_polyline(polyline)
    return uniform_pass(seam, SeamGrid.over(seam), **kwargs)


def test_comparing_passes_built_on_different_grids_is_rejected() -> None:
    attempt = gridded_on(STRAIGHT_10)
    ghost = gridded_on(STRAIGHT_12)

    with pytest.raises(ValueError, match="different grids"):
        compare_to_ghost(attempt, ghost)


def test_the_comparison_reports_the_attempts_own_deviation_not_a_difference() -> None:
    # d is already a deviation — from the seam axis — so §3.1d asks for d(s), not delta_d(s).
    attempt = gridded_on(STRAIGHT_10, y_mm=2.0)
    ghost = gridded_on(STRAIGHT_10, y_mm=0.5)

    comparison = compare_to_ghost(attempt, ghost)

    assert comparison.d_mm == pytest.approx(attempt.d_mm)
    assert comparison.d_mm[5] == pytest.approx(2.0)
    assert comparison.d_mm[5] != pytest.approx(1.5)


def test_the_deltas_are_the_attempt_minus_the_ghost() -> None:
    attempt = gridded_on(STRAIGHT_10, angle_deg=80.0, dist_mm=4.0)
    ghost = gridded_on(STRAIGHT_10, angle_deg=70.0, dist_mm=4.5)

    comparison = compare_to_ghost(attempt, ghost)

    assert comparison.delta_angle_deg == pytest.approx(np.full(10, 10.0))
    assert comparison.delta_dist_mm == pytest.approx(np.full(10, -0.5))
    assert comparison.delta_speed_mm_s[1:-1] == pytest.approx(0.0, abs=1e-9)
    assert comparison.grid is attempt.grid
    assert comparison.attempt is attempt
    assert comparison.ghost is ghost


def test_a_delta_is_unknown_where_the_ghost_never_measured_the_field() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    positions = ramp(0.0, 10.0)
    ghost_angle = np.full(positions.shape[0], 70.0)
    ghost_angle[(positions >= 2.0) & (positions < 3.0)] = np.nan
    attempt = grid_pass(*make_pass(positions, seam=seam, angle_deg=80.0), grid)
    ghost = grid_pass(*make_pass(positions, seam=seam, angle_deg=ghost_angle), grid)

    comparison = compare_to_ghost(attempt, ghost)

    assert np.isnan(comparison.delta_angle_deg[2])
    assert comparison.delta_angle_deg[3] == pytest.approx(10.0)
    # The attempt's own deviation is untouched by the ghost's missing sensor.
    assert np.isfinite(comparison.d_mm[2])
    assert comparison.d_mm[2] == pytest.approx(attempt.d_mm[2])
    assert not comparison.both_covered("angle_deg")[2]
    assert comparison.both_covered("angle_deg")[3]
    assert comparison.both_covered("d_mm").all()


def test_both_covered_needs_the_field_on_both_sides() -> None:
    seam = Seam.from_polyline(STRAIGHT_10)
    grid = SeamGrid.over(seam)
    attempt = grid_pass(*make_pass(ramp(0.0, 5.0), seam=seam), grid)
    ghost = grid_pass(*make_pass(ramp(4.0, 10.0), seam=seam), grid)

    comparison = compare_to_ghost(attempt, ghost)

    covered = comparison.both_covered("d_mm")
    assert covered.tolist() == [False] * 4 + [True, True] + [False] * 4
    assert len(comparison) == 10


def test_asking_the_comparison_about_an_unknown_field_is_rejected() -> None:
    attempt = gridded_on(STRAIGHT_10)
    comparison = compare_to_ghost(attempt, gridded_on(STRAIGHT_10))

    with pytest.raises(ValueError, match="unknown field"):
        comparison.both_covered("delta_angle_deg")
