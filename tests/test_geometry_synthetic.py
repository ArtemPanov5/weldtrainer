"""Geometry tests on hand-built inputs, where every expected value is known exactly.

These pin down the parts that are easy to get subtly wrong and that the kit does not
exercise: the sign convention of ``d``, what happens past the ends of the seam, ties at a
vertex, ``NaN`` propagation, and the fact that backtrack detection does not depend on the
exact value of its threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

from weldtrainer.domain.geometry import (
    DEFAULT_MIN_BACKTRACK_DEPTH_MM,
    Backtrack,
    Calibration,
    Projection,
    Seam,
    find_backtracks,
    project_to_seam,
)

STRAIGHT = ((0.0, 0.0), (10.0, 0.0))
CORNER = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))


def project_one(point: tuple[float, float], seam: Seam) -> tuple[float, float, int]:
    """Project a single point and return its ``s``, ``d`` and segment index.

    Args:
        point: The point in table millimetres.
        seam: The seam to project onto.

    Returns:
        ``(s_mm, d_mm, segment)`` for that one point.
    """
    result = project_to_seam(np.array([point[0]]), np.array([point[1]]), seam)
    return float(result.s_mm[0]), float(result.d_mm[0]), int(result.segment[0])


# --- calibration ----------------------------------------------------------------------


def test_to_px_follows_the_formula_from_the_format_spec() -> None:
    calibration = Calibration(origin_px=(420.0, 336.0), px_per_mm=4.0)

    x_px, y_px = calibration.to_px(np.array([0.0, 10.0]), np.array([0.0, -5.0]))

    assert x_px == pytest.approx([420.0, 460.0])
    assert y_px == pytest.approx([336.0, 316.0])


@pytest.mark.parametrize("px_per_mm", [4.0, 2.6])
def test_calibration_round_trip_returns_the_original_millimetres(px_per_mm: float) -> None:
    calibration = Calibration(origin_px=(289.5, 227.0), px_per_mm=px_per_mm)
    x_mm = np.array([-40.0, 0.0, 12.5, 230.0])
    y_mm = np.array([17.0, 0.0, -3.25, 58.0])

    x_back, y_back = calibration.to_mm(*calibration.to_px(x_mm, y_mm))

    assert x_back == pytest.approx(x_mm, abs=1e-12)
    assert y_back == pytest.approx(y_mm, abs=1e-12)


def test_calibration_passes_nan_through_both_directions() -> None:
    calibration = Calibration(origin_px=(100.0, 100.0), px_per_mm=4.0)
    nan = np.array([np.nan])

    x_mm, y_mm = calibration.to_mm(nan, nan)
    x_px, y_px = calibration.to_px(nan, nan)

    assert np.isnan([x_mm[0], y_mm[0], x_px[0], y_px[0]]).all()


@pytest.mark.parametrize("px_per_mm", [0.0, -4.0, float("nan")])
def test_calibration_with_a_non_positive_scale_is_rejected(px_per_mm: float) -> None:
    with pytest.raises(ValueError, match="px_per_mm"):
        Calibration(origin_px=(0.0, 0.0), px_per_mm=px_per_mm)


# --- seam construction ----------------------------------------------------------------


def test_seam_from_polyline_computes_lengths_and_cumulative_distances() -> None:
    seam = Seam.from_polyline(((0.0, 0.0), (3.0, 4.0), (3.0, 9.0)))

    assert seam.segment_length_mm == pytest.approx([5.0, 5.0])
    assert seam.vertex_s_mm == pytest.approx([0.0, 5.0, 10.0])
    assert seam.segment_unit[0] == pytest.approx([0.6, 0.8])
    assert seam.segment_unit[1] == pytest.approx([0.0, 1.0])
    assert seam.length_mm == pytest.approx(10.0)


def test_seam_from_a_single_point_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2 points"):
        Seam.from_polyline([(1.0, 2.0)])


def test_seam_with_two_coinciding_vertices_names_the_offending_index() -> None:
    with pytest.raises(ValueError, match="vertices 1 and 2 coincide"):
        Seam.from_polyline([(0.0, 0.0), (5.0, 0.0), (5.0, 0.0), (9.0, 0.0)])


def test_seam_with_a_non_finite_vertex_is_rejected() -> None:
    with pytest.raises(ValueError, match="vertex 1"):
        Seam.from_polyline([(0.0, 0.0), (np.nan, 1.0)])


# --- projection onto a straight seam --------------------------------------------------


@pytest.mark.parametrize(
    ("point", "expected_s", "expected_d"),
    [
        ((5.0, 2.0), 5.0, 2.0),
        ((5.0, -2.0), 5.0, -2.0),
        ((0.0, 0.0), 0.0, 0.0),
        ((10.0, 0.0), 10.0, 0.0),
        # Past either end, s clamps to the end and d becomes the distance to that end
        # vertex: 3 mm here, because the point sits 3 mm beyond the seam on its axis.
        ((-3.0, 0.0), 0.0, 3.0),
        ((13.0, 0.0), 10.0, 3.0),
    ],
)
def test_projection_on_a_straight_seam_matches_hand_computed_values(
    point: tuple[float, float], expected_s: float, expected_d: float
) -> None:
    s_mm, d_mm, _ = project_one(point, Seam.from_polyline(STRAIGHT))

    assert s_mm == pytest.approx(expected_s)
    assert d_mm == pytest.approx(expected_d)


def test_deviation_past_the_end_is_the_distance_to_the_vertex_not_the_perpendicular() -> None:
    # (-3, 4) is 5 mm from the start vertex but only 4 mm from the seam's infinite line.
    # Reporting 4 would place the point inside a +-4 mm corridor although it is 5 mm off.
    s_mm, d_mm, _ = project_one((-3.0, 4.0), Seam.from_polyline(STRAIGHT))

    assert s_mm == pytest.approx(0.0)
    assert abs(d_mm) == pytest.approx(5.0)


# --- projection onto a right-angle polyline -------------------------------------------


@pytest.mark.parametrize(
    ("point", "expected_s"),
    [((5.0, 0.0), 5.0), ((10.0, 0.0), 10.0), ((10.0, 5.0), 15.0), ((10.0, 10.0), 20.0)],
)
def test_projection_on_a_corner_seam_accumulates_length_across_segments(
    point: tuple[float, float], expected_s: float
) -> None:
    s_mm, d_mm, _ = project_one(point, Seam.from_polyline(CORNER))

    assert s_mm == pytest.approx(expected_s)
    assert d_mm == pytest.approx(0.0)


def test_point_exactly_on_a_vertex_is_assigned_to_the_lower_segment_index() -> None:
    # Both adjoining segments touch (10, 0) at distance 0; argmin keeps the first minimum.
    # Deterministic, and s is the same either way because both feet are the shared vertex.
    s_mm, _, segment = project_one((10.0, 0.0), Seam.from_polyline(CORNER))

    assert segment == 0
    assert s_mm == pytest.approx(10.0)


# --- the sign of d --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("point", "expected_d"),
    [
        # Segment 0 runs to the right, so +y (down in the frame) is the positive side.
        ((5.0, 3.0), 3.0),
        ((5.0, -3.0), -3.0),
    ],
)
def test_sign_of_d_on_a_rightward_segment_follows_the_image_y_axis(
    point: tuple[float, float], expected_d: float
) -> None:
    _, d_mm, segment = project_one(point, Seam.from_polyline(CORNER))

    assert segment == 0
    assert d_mm == pytest.approx(expected_d)


@pytest.mark.parametrize(
    ("point", "expected_d"),
    [
        # Segment 1 runs downwards, so the positive side is -x: the same side relative to
        # the direction of travel, which is what the cross product measures.
        ((8.0, 5.0), 2.0),
        ((12.0, 5.0), -2.0),
    ],
)
def test_sign_of_d_on_a_downward_segment_stays_on_the_same_side_of_travel(
    point: tuple[float, float], expected_d: float
) -> None:
    _, d_mm, segment = project_one(point, Seam.from_polyline(CORNER))

    assert segment == 1
    assert d_mm == pytest.approx(expected_d)


# --- NaN and dtypes -------------------------------------------------------------------


def test_non_finite_input_yields_nan_and_no_segment_without_touching_its_neighbours() -> None:
    seam = Seam.from_polyline(STRAIGHT)
    x_mm = np.array([2.0, np.nan, 4.0, np.inf, 6.0])
    y_mm = np.array([1.0, 1.0, np.nan, 1.0, -1.0])

    result = project_to_seam(x_mm, y_mm, seam)

    assert np.isnan(result.s_mm[[1, 2, 3]]).all()
    assert np.isnan(result.d_mm[[1, 2, 3]]).all()
    assert result.segment[[1, 2, 3]].tolist() == [-1, -1, -1]
    assert result.s_mm[[0, 4]] == pytest.approx([2.0, 6.0])
    assert result.d_mm[[0, 4]] == pytest.approx([1.0, -1.0])
    assert result.segment[[0, 4]].tolist() == [0, 0]


def test_projection_of_an_all_nan_stream_is_empty_of_results_but_well_formed() -> None:
    nan = np.full(3, np.nan)

    result = project_to_seam(nan, nan, Seam.from_polyline(STRAIGHT))

    assert len(result) == 3
    assert np.isnan(result.s_mm).all()
    assert result.segment.tolist() == [-1, -1, -1]


def test_projection_arrays_carry_the_documented_dtypes() -> None:
    result = project_to_seam(
        np.array([1.0, 2.0]), np.array([0.0, 0.0]), Seam.from_polyline(STRAIGHT)
    )

    assert result.s_mm.dtype == np.float64
    assert result.d_mm.dtype == np.float64
    assert result.segment.dtype == np.int64


def test_projection_of_mismatched_coordinate_arrays_is_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        project_to_seam(np.array([1.0, 2.0]), np.array([0.0]), Seam.from_polyline(STRAIGHT))


def test_projection_rejects_arrays_that_are_not_one_dimensional() -> None:
    grid = np.zeros((2, 2))

    with pytest.raises(ValueError, match="1-dimensional"):
        project_to_seam(grid, grid, Seam.from_polyline(STRAIGHT))


def test_projection_rejects_a_wrong_dtype_for_the_segment_index() -> None:
    with pytest.raises(ValueError, match="segment must have dtype"):
        Projection(
            s_mm=np.zeros(2),
            d_mm=np.zeros(2),
            segment=np.zeros(2, dtype=np.int32),
        )


# --- point_at -------------------------------------------------------------------------


def test_point_at_round_trips_through_projection_for_a_grid_of_distances() -> None:
    seam = Seam.from_polyline(CORNER)
    requested = np.linspace(0.0, seam.length_mm, 41)

    points = seam.point_at(requested)
    result = project_to_seam(points[:, 0], points[:, 1], seam)

    assert points.shape == (41, 2)
    assert result.s_mm == pytest.approx(requested)
    assert result.d_mm == pytest.approx(np.zeros(41), abs=1e-12)


def test_point_at_clamps_distances_outside_the_seam_to_its_ends() -> None:
    seam = Seam.from_polyline(CORNER)

    points = seam.point_at(np.array([-50.0, 0.0, seam.length_mm, 500.0]))

    assert points[0] == pytest.approx([0.0, 0.0])
    assert points[1] == pytest.approx([0.0, 0.0])
    assert points[2] == pytest.approx([10.0, 10.0])
    assert points[3] == pytest.approx([10.0, 10.0])


def test_point_at_returns_nan_for_a_non_finite_distance() -> None:
    seam = Seam.from_polyline(STRAIGHT)

    points = seam.point_at(np.array([np.nan, 5.0]))

    assert np.isnan(points[0]).all()
    assert points[1] == pytest.approx([5.0, 0.0])


# --- backtracks -----------------------------------------------------------------------


def times(count: int, *, step: int = 10) -> np.ndarray:
    """Build a regular timestamp array.

    Args:
        count: Number of samples.
        step: Milliseconds between samples.

    Returns:
        An ``int64`` array of ``count`` timestamps.
    """
    return np.arange(count, dtype=np.int64) * step


def valley(depth_mm: float) -> np.ndarray:
    """Build an ``s`` profile that rises, dips by ``depth_mm`` and rises again.

    The dip occupies indices 11..13: index 14 is back at the previous maximum, which ends
    the run because the retreat is no longer positive.

    Args:
        depth_mm: Depth of the dip, in millimetres.

    Returns:
        A ``float64`` array of 17 samples.
    """
    rise = np.arange(0.0, 101.0, 10.0)
    dip = np.array([100.0 - depth_mm / 2.0, 100.0 - depth_mm, 100.0 - depth_mm / 2.0])
    recover = np.array([100.0, 105.0, 110.0, 115.0])
    return np.concatenate([rise, dip, recover])


def test_monotonic_s_produces_no_backtracks() -> None:
    s_mm = np.arange(0.0, 50.0, 0.5)

    assert find_backtracks(s_mm, times(s_mm.size)) == []


def test_a_single_valley_is_reported_once_with_its_depth_and_span() -> None:
    s_mm = valley(10.0)

    found = find_backtracks(s_mm, times(s_mm.size))

    assert found == [
        Backtrack(
            start_index=11,
            end_index=13,
            depth_mm=10.0,
            duration_ms=20,
            s_peak_mm=100.0,
            s_lowest_mm=90.0,
        )
    ]


@pytest.mark.parametrize("min_depth_mm", [1.5, 2.0, 3.0, 5.0])
def test_a_valley_is_detected_identically_across_plausible_thresholds(
    min_depth_mm: float,
) -> None:
    s_mm = valley(10.0)

    found = find_backtracks(s_mm, times(s_mm.size), min_depth_mm=min_depth_mm)

    assert found == find_backtracks(s_mm, times(s_mm.size))
    assert len(found) == 1
    assert found[0].depth_mm == pytest.approx(10.0)


def test_shallow_ripple_is_ignored_at_the_default_threshold() -> None:
    s_mm = np.array([0.0, 1.0, 0.5, 1.5, 1.2, 2.0, 1.8, 3.0])

    assert find_backtracks(s_mm, times(s_mm.size)) == []
    # The ripple is really there; only the threshold keeps it out of the result.
    assert len(find_backtracks(s_mm, times(s_mm.size), min_depth_mm=0.4)) == 1


def test_threshold_applies_to_the_depth_of_a_run_not_to_its_individual_samples() -> None:
    # The dip crosses 2 mm only at its bottom, and noise pushes it back above the threshold
    # in the middle. Thresholding sample by sample would split this into two backtracks.
    s_mm = np.array([0.0, 10.0, 8.5, 7.0, 9.5, 7.2, 9.8, 10.0, 11.0])

    found = find_backtracks(s_mm, times(s_mm.size), min_depth_mm=DEFAULT_MIN_BACKTRACK_DEPTH_MM)

    assert len(found) == 1
    assert found[0].start_index == 2
    assert found[0].end_index == 6
    assert found[0].depth_mm == pytest.approx(3.0)


def test_nan_in_s_does_not_poison_the_running_maximum_or_shift_the_indices() -> None:
    s_mm = valley(10.0)
    s_mm[12] = np.nan  # the deepest sample of the dip is unknown

    found = find_backtracks(s_mm, times(s_mm.size))

    # Dropping the bottom of the dip leaves 5 mm of it, measured from the samples that are
    # known. The run is not split by the hole, and both indices address the original array —
    # a running maximum taken over the raw array would have been NaN from index 12 onwards.
    assert len(found) == 1
    assert (found[0].start_index, found[0].end_index) == (11, 13)
    assert found[0].depth_mm == pytest.approx(5.0)
    assert found[0].duration_ms == 20


def test_a_trailing_nan_does_not_hide_an_earlier_backtrack() -> None:
    s_mm = valley(10.0)
    s_mm[-1] = np.nan

    found = find_backtracks(s_mm, times(s_mm.size))

    assert len(found) == 1
    assert found[0].start_index == 11


@pytest.mark.parametrize("count", [0, 1])
def test_a_stream_too_short_to_retreat_produces_no_backtracks(count: int) -> None:
    s_mm = np.zeros(count)

    assert find_backtracks(s_mm, times(count)) == []


def test_an_all_nan_stream_produces_no_backtracks() -> None:
    s_mm = np.full(5, np.nan)

    assert find_backtracks(s_mm, times(5)) == []


def test_backtracks_of_mismatched_arrays_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        find_backtracks(np.zeros(4), times(3))
