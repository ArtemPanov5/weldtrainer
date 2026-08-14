"""Scoring on hand-built passes, where every share of length is known exactly.

The exercise below is a test fixture, not the kit's: its tolerances are chosen so that a cell
either obviously passes or obviously fails, and every score is a round fraction of a 10 mm
seam. The kit's own numbers live in ``test_scoring_kit.py``.

The point most of these tests defend is the denominator. A parameter is scored over the length
where it is *known*, not over the whole seam, so a sensor dropout must move both the numerator
and the denominator and must never look like a mistake by the welder.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from weldtrainer.domain.geometry import Projection, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, grid_pass
from weldtrainer.domain.models import Exercise, MetricsStream
from weldtrainer.domain.scoring import (
    PARAMETER_NAMES,
    parameter_bounds,
    per_sample_violations,
    score_pass,
)

SEAM_10 = [(0.0, 0.0), (10.0, 0.0)]
SEAM_10_5 = [(0.0, 0.0), (10.5, 0.0)]

SAMPLE_STEP_MS = 10
SAMPLES_PER_MM = 50
"""50 samples per millimetre at 10 ms each is a travel speed of exactly 2 mm/s."""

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


def make_exercise(**overrides: Any) -> Exercise:
    """Build the fixture exercise, optionally with fields replaced.

    Args:
        **overrides: Fields to replace in the base configuration.

    Returns:
        The parsed exercise.
    """
    return Exercise.model_validate({**BASE_EXERCISE, **overrides})


def ramp(start_mm: float, stop_mm: float) -> np.ndarray:
    """Return positions from ``start_mm`` to ``stop_mm`` inclusive, 50 per millimetre.

    Args:
        start_mm: First position, in millimetres.
        stop_mm: Last position, in millimetres.

    Returns:
        A ``float64`` array of positions.
    """
    steps = int(round((stop_mm - start_mm) * SAMPLES_PER_MM))
    return start_mm + np.arange(steps + 1, dtype=np.float64) / SAMPLES_PER_MM


def gridded_pass(
    *,
    polyline: list[tuple[float, float]] = SEAM_10,
    d_mm: np.ndarray | float = 0.0,
    angle_deg: np.ndarray | float = 75.0,
    dist_mm: np.ndarray | float = 3.0,
) -> GriddedPass:
    """Grid a pass that runs the whole seam at 2 mm/s.

    Args:
        polyline: The seam to run along.
        d_mm: Lateral offset from the seam axis, scalar or one value per sample.
        angle_deg: Electrode angle, scalar or one value per sample.
        dist_mm: Distance to the workpiece, scalar or one value per sample.

    Returns:
        The gridded pass.
    """
    seam = Seam.from_polyline(polyline)
    x_mm = ramp(0.0, seam.length_mm)
    shape = x_mm.shape

    def spread(value: np.ndarray | float) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=np.float64), shape).astype(np.float64)

    y_mm = spread(d_mm)
    stream = MetricsStream(
        t_ms=np.arange(shape[0], dtype=np.int64) * SAMPLE_STEP_MS,
        x_px=x_mm.copy(),
        y_px=y_mm.copy(),
        angle_deg=spread(angle_deg),
        dist_mm=spread(dist_mm),
        valid=np.ones(shape, dtype=np.bool_),
    )
    return grid_pass(project_to_seam(x_mm, y_mm, seam), stream, SeamGrid.over(seam))


def step_at(threshold_mm: float, before: float, after: float) -> np.ndarray:
    """Return a per-sample value that changes at one position along the seam.

    Args:
        threshold_mm: Position where the value changes, in millimetres.
        before: Value at positions below the threshold.
        after: Value from the threshold onwards.

    Returns:
        One value per sample of a full-length pass over the 10 mm seam.
    """
    positions = ramp(0.0, 10.0)
    return np.where(positions < threshold_mm, before, after)


def projected_pass(
    *,
    polyline: list[tuple[float, float]] = SEAM_10,
    d_mm: np.ndarray | float = 0.0,
    angle_deg: np.ndarray | float = 75.0,
    dist_mm: np.ndarray | float = 3.0,
) -> tuple[Projection, MetricsStream, GriddedPass]:
    """Build the same pass as :func:`gridded_pass`, keeping what it was built from.

    :func:`~weldtrainer.domain.scoring.per_sample_violations` works on the stream rather than
    on the grid, so it needs the two intermediate values the gridded pass is derived from.

    Args:
        polyline: The seam to run along.
        d_mm: Lateral offset from the seam axis, scalar or one value per sample.
        angle_deg: Electrode angle, scalar or one value per sample.
        dist_mm: Distance to the workpiece, scalar or one value per sample.

    Returns:
        The projection, the stream and the gridded pass.
    """
    seam = Seam.from_polyline(polyline)
    x_mm = ramp(0.0, seam.length_mm)
    shape = x_mm.shape

    def spread(value: np.ndarray | float) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=np.float64), shape).astype(np.float64)

    y_mm = spread(d_mm)
    stream = MetricsStream(
        t_ms=np.arange(shape[0], dtype=np.int64) * SAMPLE_STEP_MS,
        x_px=x_mm.copy(),
        y_px=y_mm.copy(),
        angle_deg=spread(angle_deg),
        dist_mm=spread(dist_mm),
        valid=np.ones(shape, dtype=np.bool_),
    )
    projection = project_to_seam(x_mm, y_mm, seam)
    return projection, stream, grid_pass(projection, stream, SeamGrid.over(seam))


def _with_speed(gridded: GriddedPass, speed_mm_s: np.ndarray) -> GriddedPass:
    """Return the same gridded pass with a different per-cell speed.

    Rewriting the speed by hand is how the tests below reach the two cases the kit only shows
    once each: a single cell far outside the band, and a cell whose speed nobody measured.

    Args:
        gridded: The pass to copy.
        speed_mm_s: The per-cell speeds to put in its place.

    Returns:
        The copy.
    """
    return GriddedPass(
        grid=gridded.grid,
        d_mm=gridded.d_mm,
        angle_deg=gridded.angle_deg,
        dist_mm=gridded.dist_mm,
        speed_mm_s=speed_mm_s,
        sample_count=gridded.sample_count,
        dwell_ms=gridded.dwell_ms,
        traversed_unsampled=gridded.traversed_unsampled,
    )


# --- the share of length ------------------------------------------------------------------


def test_a_pass_inside_every_tolerance_scores_one_everywhere() -> None:
    score = score_pass(gridded_pass(), make_exercise())

    assert [parameter.name for parameter in score.parameters] == list(PARAMETER_NAMES)
    for parameter in score.parameters:
        assert parameter.score == pytest.approx(1.0)
        assert parameter.coverage == pytest.approx(1.0)
        assert parameter.in_range_mm == pytest.approx(10.0)
    assert score.total == pytest.approx(1.0)


def test_a_parameter_scores_the_share_of_the_length_it_stayed_in_tolerance() -> None:
    # The electrode leaves the ±1 mm corridor at the halfway point and never returns.
    score = score_pass(gridded_pass(d_mm=step_at(5.0, 0.0, 2.0)), make_exercise())

    trajectory = score.by_name("trajectory")
    assert trajectory.score == pytest.approx(0.5)
    assert trajectory.in_range_mm == pytest.approx(5.0)
    assert trajectory.covered_mm == pytest.approx(10.0)
    assert trajectory.seam_length_mm == pytest.approx(10.0)


def test_the_share_is_weighted_by_cell_width_and_not_counted_in_cells() -> None:
    # A 10.5 mm seam is 11 cells, the last of them 0.5 mm wide. Failing that tail costs half
    # a millimetre of seam, not a whole cell.
    positions = ramp(0.0, 10.5)
    score = score_pass(
        gridded_pass(polyline=SEAM_10_5, d_mm=np.where(positions < 10.0, 0.0, 2.0)),
        make_exercise(seam_polyline_mm=SEAM_10_5),
    )

    trajectory = score.by_name("trajectory")
    assert trajectory.score == pytest.approx(10.0 / 10.5)
    assert trajectory.score != pytest.approx(10.0 / 11.0)
    assert trajectory.seam_length_mm == pytest.approx(10.5)


@pytest.mark.parametrize(
    ("name", "field", "outside"),
    [
        ("angle", "angle_deg", 86.0),
        ("distance", "dist_mm", 1.0),
    ],
)
def test_each_parameter_is_scored_against_its_own_field(
    name: str, field: str, outside: float
) -> None:
    values = step_at(2.0, 75.0 if name == "angle" else 3.0, outside)
    kwargs = {"angle_deg": values} if name == "angle" else {"dist_mm": values}

    score = score_pass(gridded_pass(**kwargs), make_exercise())

    assert score.by_name(name).field == field
    assert score.by_name(name).score == pytest.approx(0.2)
    for other in score.parameters:
        if other.name != name:
            assert other.score == pytest.approx(1.0)


def test_a_value_exactly_on_a_tolerance_bound_counts_as_in_range() -> None:
    on_the_bound = score_pass(gridded_pass(d_mm=1.0, angle_deg=85.0, dist_mm=2.0), make_exercise())
    just_outside = score_pass(gridded_pass(d_mm=1.0 + 1e-9), make_exercise())

    assert on_the_bound.by_name("trajectory").score == pytest.approx(1.0)
    assert on_the_bound.by_name("angle").score == pytest.approx(1.0)
    assert on_the_bound.by_name("distance").score == pytest.approx(1.0)
    assert just_outside.by_name("trajectory").score == pytest.approx(0.0)


def test_the_trajectory_corridor_is_symmetric_about_the_seam_axis() -> None:
    # corridor_halfwidth_mm is a half-width: the band is [-w, +w], not [0, w].
    score = score_pass(gridded_pass(d_mm=-0.5), make_exercise())

    assert score.by_name("trajectory").score == pytest.approx(1.0)
    assert score_pass(gridded_pass(d_mm=-1.5), make_exercise()).by_name(
        "trajectory"
    ).score == pytest.approx(0.0)


# --- coverage as the denominator -----------------------------------------------------------


def test_a_stretch_with_no_data_leaves_both_halves_of_the_fraction() -> None:
    # The angle sensor is down over 3 mm of a seam that is otherwise welded perfectly. Those
    # 3 mm are neither a mistake nor an achievement: the score stays 1.0 and the coverage
    # reports the hole.
    positions = ramp(0.0, 10.0)
    angle = np.where((positions >= 4.0) & (positions < 7.0), np.nan, 75.0)

    score = score_pass(gridded_pass(angle_deg=angle), make_exercise())

    angle_score = score.by_name("angle")
    assert angle_score.score == pytest.approx(1.0)
    assert angle_score.covered_mm == pytest.approx(7.0)
    assert angle_score.coverage == pytest.approx(0.7)
    assert score.by_name("trajectory").coverage == pytest.approx(1.0)


def test_a_hole_does_not_hide_a_failure_outside_it() -> None:
    positions = ramp(0.0, 10.0)
    angle = np.full(positions.shape[0], 75.0)
    angle[(positions >= 4.0) & (positions < 7.0)] = np.nan
    angle[positions >= 7.0] = 90.0

    score = score_pass(gridded_pass(angle_deg=angle), make_exercise())

    angle_score = score.by_name("angle")
    assert angle_score.covered_mm == pytest.approx(7.0)
    assert angle_score.in_range_mm == pytest.approx(4.0)
    assert angle_score.score == pytest.approx(4.0 / 7.0)


def test_a_parameter_with_no_data_at_all_scores_nan_and_leaves_the_total_alone() -> None:
    # Counting the missing parameter as zero would drag the total to 0.7; dropping it keeps
    # the integral score an average of what was actually measured.
    score = score_pass(gridded_pass(angle_deg=np.nan), make_exercise())

    angle = score.by_name("angle")
    assert np.isnan(angle.score)
    assert angle.covered_mm == 0.0
    assert angle.coverage == pytest.approx(0.0)
    assert score.total == pytest.approx(1.0)


def test_a_pass_that_never_reached_the_seam_scores_nothing_rather_than_zero() -> None:
    seam = Seam.from_polyline(SEAM_10)
    grid = SeamGrid.over(seam)
    count = 20
    nothing = np.full(count, np.nan)
    stream = MetricsStream(
        t_ms=np.arange(count, dtype=np.int64) * SAMPLE_STEP_MS,
        x_px=nothing.copy(),
        y_px=nothing.copy(),
        angle_deg=nothing.copy(),
        dist_mm=nothing.copy(),
        valid=np.zeros(count, dtype=np.bool_),
    )

    gridded = grid_pass(project_to_seam(nothing, nothing, seam), stream, grid)

    score = score_pass(gridded, make_exercise())

    assert all(np.isnan(parameter.score) for parameter in score.parameters)
    assert np.isnan(score.total)


# --- weights and the integral score --------------------------------------------------------


def test_the_total_is_the_weighted_mean_of_the_parameter_scores() -> None:
    score = score_pass(gridded_pass(d_mm=step_at(5.0, 0.0, 2.0)), make_exercise())

    assert score.by_name("trajectory").score == pytest.approx(0.5)
    assert score.total == pytest.approx(0.4 * 0.5 + 0.3 + 0.2 + 0.1)


def test_scaling_every_weight_leaves_the_total_unchanged() -> None:
    gridded = gridded_pass(d_mm=step_at(5.0, 0.0, 2.0))
    weights = BASE_EXERCISE["weights"]

    unit = score_pass(gridded, make_exercise())
    doubled = score_pass(
        gridded, make_exercise(weights={name: 2.0 * w for name, w in weights.items()})
    )

    assert unit.total == pytest.approx(0.8)
    assert doubled.total == pytest.approx(unit.total)


def test_weights_that_do_not_sum_to_one_still_give_a_total_inside_the_unit_interval() -> None:
    gridded = gridded_pass(d_mm=step_at(5.0, 0.0, 2.0))

    score = score_pass(
        gridded,
        make_exercise(
            weights={"trajectory": 7.0, "angle": 7.0, "distance": 7.0, "speed": 7.0}
        ),
    )

    assert score.total == pytest.approx((0.5 + 1.0 + 1.0 + 1.0) / 4.0)
    assert 0.0 <= score.total <= 1.0


def test_a_parameter_the_config_does_not_weight_is_reported_but_not_counted() -> None:
    weights = {"trajectory": 0.5, "angle": 0.3, "distance": 0.2}

    score = score_pass(
        gridded_pass(), make_exercise(weights=weights, speed_range_mm_s=[10.0, 20.0])
    )

    speed = score.by_name("speed")
    assert speed.weight == 0.0
    assert speed.score == pytest.approx(0.0)
    assert score.total == pytest.approx(1.0)


def test_a_config_that_weights_nothing_yields_no_total() -> None:
    score = score_pass(gridded_pass(), make_exercise(weights={}))

    assert np.isnan(score.total)
    assert [parameter.weight for parameter in score.parameters] == [0.0] * 4
    assert all(parameter.score == pytest.approx(1.0) for parameter in score.parameters)


# --- editing the config changes the score (acceptance criterion §6) -------------------------


def test_narrowing_a_range_lowers_that_parameters_score_without_touching_code() -> None:
    gridded = gridded_pass(angle_deg=step_at(6.0, 75.0, 84.0))

    wide = score_pass(gridded, make_exercise())
    narrow = score_pass(gridded, make_exercise(angle_range_deg=[70.0, 80.0]))

    assert wide.by_name("angle").score == pytest.approx(1.0)
    assert narrow.by_name("angle").score == pytest.approx(0.6)
    assert narrow.total < wide.total


def test_widening_a_range_until_everything_fits_scores_exactly_one() -> None:
    gridded = gridded_pass(dist_mm=step_at(3.0, 3.0, 40.0))

    tight = score_pass(gridded, make_exercise())
    wide = score_pass(gridded, make_exercise(dist_range_mm=[0.0, 1000.0]))

    assert tight.by_name("distance").score == pytest.approx(0.3)
    assert wide.by_name("distance").score == pytest.approx(1.0)


def test_moving_the_weight_onto_one_parameter_moves_the_total_towards_its_score() -> None:
    gridded = gridded_pass(d_mm=step_at(5.0, 0.0, 2.0))

    balanced = score_pass(gridded, make_exercise())
    trajectory_heavy = score_pass(
        gridded,
        make_exercise(
            weights={"trajectory": 0.8, "angle": 0.0667, "distance": 0.0667, "speed": 0.0667}
        ),
    )

    assert balanced.total == pytest.approx(0.8)
    assert trajectory_heavy.total < balanced.total
    # (0.8 * 0.5 + 3 * 0.0667) / (0.8 + 3 * 0.0667): the weights sum to 1.0001, and the
    # normalisation is what keeps that from leaking into the score.
    assert trajectory_heavy.total == pytest.approx(0.6001 / 1.0001)


# --- rejected configurations ---------------------------------------------------------------


def test_an_unknown_score_rule_is_rejected_rather_than_scored_as_the_known_one() -> None:
    with pytest.raises(ValueError, match="unsupported score_rule"):
        score_pass(gridded_pass(), make_exercise(score_rule="worst_segment"))


def test_a_weight_for_a_parameter_that_cannot_be_scored_is_rejected() -> None:
    weights = {**BASE_EXERCISE["weights"], "penetration": 0.5}

    with pytest.raises(ValueError, match="unknown parameter"):
        score_pass(gridded_pass(), make_exercise(weights=weights))


def test_scoring_a_pass_gridded_over_a_different_seam_is_rejected() -> None:
    with pytest.raises(ValueError, match="different seam"):
        score_pass(gridded_pass(), make_exercise(seam_polyline_mm=SEAM_10_5))


def test_asking_the_score_for_a_parameter_that_was_not_scored_is_rejected() -> None:
    score = score_pass(gridded_pass(), make_exercise())

    with pytest.raises(ValueError, match="unknown parameter"):
        score.by_name("penetration")


# --- the tolerance bounds, published for whoever draws them ---------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("trajectory", (-1.0, 1.0)),
        ("angle", (70.0, 85.0)),
        ("distance", (2.0, 5.0)),
        ("speed", (1.5, 4.0)),
    ],
)
def test_each_parameter_reports_the_band_the_config_states(
    name: str, expected: tuple[float, float]
) -> None:
    low, high = parameter_bounds(make_exercise(), name)

    assert (low, high) == pytest.approx(expected)


def test_the_trajectory_band_is_the_corridor_half_width_mirrored() -> None:
    # The one asymmetric parameter: the config gives a half-width, the band is signed.
    exercise = make_exercise(corridor_halfwidth_mm=2.5)

    low, high = parameter_bounds(exercise, "trajectory")

    assert (low, high) == pytest.approx((-2.5, 2.5))
    assert low == pytest.approx(-high)


def test_editing_the_config_moves_the_bounds_without_touching_code() -> None:
    widened = make_exercise(angle_range_deg=[60.0, 95.0])

    assert parameter_bounds(widened, "angle") == pytest.approx((60.0, 95.0))


def test_asking_for_the_bounds_of_an_unknown_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown parameter"):
        parameter_bounds(make_exercise(), "penetration")


def test_the_score_and_the_bounds_are_read_from_the_same_place() -> None:
    # Not a tautology: it is the reason parameter_bounds exists. A value one hair outside the
    # published band must also be outside the band the score is computed with, or the colour
    # on the frame and the number in the report would disagree.
    exercise = make_exercise()
    low, high = parameter_bounds(exercise, "angle")

    just_inside = score_pass(gridded_pass(angle_deg=high), exercise)
    just_outside = score_pass(gridded_pass(angle_deg=np.nextafter(high, np.inf)), exercise)

    assert just_inside.by_name("angle").score == pytest.approx(1.0)
    assert just_outside.by_name("angle").score == pytest.approx(0.0)
    assert low < high


# --- per-sample violations ------------------------------------------------------------------


def test_a_pass_inside_every_tolerance_violates_nothing() -> None:
    projection, stream, gridded = projected_pass()

    violations = per_sample_violations(projection, stream, gridded, make_exercise())

    assert sorted(violations) == sorted(PARAMETER_NAMES)
    for name, flags in violations.items():
        assert flags.shape == (len(stream),), name
        assert flags.dtype == np.dtype(np.bool_), name
        assert not flags.any(), name


@pytest.mark.parametrize(
    ("parameter", "field", "value"),
    [
        ("angle", "angle_deg", 95.0),
        ("angle", "angle_deg", 60.0),
        ("distance", "dist_mm", 7.0),
        ("distance", "dist_mm", 0.5),
    ],
)
def test_a_value_outside_its_band_is_flagged_on_every_sample(
    parameter: str, field: str, value: float
) -> None:
    projection, stream, gridded = projected_pass(**{field: value})

    violations = per_sample_violations(projection, stream, gridded, make_exercise())

    assert violations[parameter].all()
    assert not violations["trajectory"].any()


@pytest.mark.parametrize("parameter", ["angle", "distance"])
@pytest.mark.parametrize("edge", ["low", "high"])
def test_a_value_exactly_on_a_bound_is_not_a_violation(parameter: str, edge: str) -> None:
    # The band is inclusive, here as in the score. A pass sitting exactly on the limit is
    # welding at the limit, not outside it.
    exercise = make_exercise()
    low, high = parameter_bounds(exercise, parameter)
    field = {"angle": "angle_deg", "distance": "dist_mm"}[parameter]
    projection, stream, gridded = projected_pass(**{field: low if edge == "low" else high})

    violations = per_sample_violations(projection, stream, gridded, exercise)

    assert not violations[parameter].any()


def test_a_value_one_step_outside_a_bound_is_a_violation() -> None:
    # The other side of the test above: the boundary is where the verdict changes, and it
    # changes at the smallest representable step past it.
    exercise = make_exercise()
    _, high = parameter_bounds(exercise, "distance")
    projection, stream, gridded = projected_pass(dist_mm=np.nextafter(high, np.inf))

    violations = per_sample_violations(projection, stream, gridded, exercise)

    assert violations["distance"].all()


def test_an_unmeasured_value_is_not_counted_as_a_violation() -> None:
    # The point of the whole function: a sensor that dropped out is not a mistake the welder
    # made. NaN comes back False, exactly like a value in tolerance.
    angle = step_at(5.0, 75.0, np.nan)
    projection, stream, gridded = projected_pass(angle_deg=angle)

    violations = per_sample_violations(projection, stream, gridded, make_exercise())

    assert not violations["angle"].any()
    assert np.isnan(stream.angle_deg).sum() > 0


def test_an_unmeasured_value_is_not_a_violation_even_when_the_band_is_impossible() -> None:
    # Guards the implementation rather than the rule: comparing NaN against anything is False,
    # so a band nothing can satisfy must still leave the NaN samples unflagged.
    exercise = make_exercise(dist_range_mm=[10.0, 11.0])
    projection, stream, gridded = projected_pass(dist_mm=np.nan)

    violations = per_sample_violations(projection, stream, gridded, exercise)

    assert not violations["distance"].any()


def test_the_trajectory_violation_follows_the_lateral_deviation() -> None:
    # d is signed, and the corridor is symmetric: the same excursion counts on either side.
    exercise = make_exercise(corridor_halfwidth_mm=1.0)
    projection, stream, gridded = projected_pass(d_mm=step_at(5.0, 0.5, -1.5))

    violations = per_sample_violations(projection, stream, gridded, exercise)

    flagged = violations["trajectory"]
    assert flagged.any()
    assert np.array_equal(flagged, np.abs(projection.d_mm) > 1.0)


def test_the_speed_of_a_sample_is_the_speed_of_the_cell_it_landed_in() -> None:
    # Speed is measured over a cell, not over a sample, so it has to be spread back over the
    # samples that fall in that cell before a sample can be judged on it. One cell is given an
    # impossible speed and exactly its own samples must come back flagged — no more, no fewer.
    exercise = make_exercise()
    projection, stream, gridded = projected_pass()
    speed = gridded.speed_mm_s.copy()
    speed[3] = 100.0
    one_fast_cell = _with_speed(gridded, speed)

    violations = per_sample_violations(projection, stream, one_fast_cell, exercise)

    expected = gridded.grid.cell_of(projection.s_mm) == 3
    assert expected.sum() == SAMPLES_PER_MM
    assert np.array_equal(violations["speed"], expected)


def test_a_sample_whose_cell_has_no_speed_is_not_a_speed_violation() -> None:
    # A cell crossed while the stream was down has no speed; the samples pointing at it must
    # come back unknown rather than be judged against a number nobody measured.
    exercise = make_exercise(speed_range_mm_s=[2.5, 4.0])
    projection, stream, gridded = projected_pass()
    silenced = _with_speed(gridded, np.full_like(gridded.speed_mm_s, np.nan))

    violations = per_sample_violations(projection, stream, silenced, exercise)

    assert not violations["speed"].any()


def test_a_sample_with_no_position_violates_nothing_it_is_measured_by() -> None:
    # No coordinates means no d and no cell, so neither trajectory nor speed can be judged;
    # the angle recorded at that moment still can be.
    exercise = make_exercise(speed_range_mm_s=[2.5, 4.0], angle_range_deg=[70.0, 85.0])
    projection, stream, gridded = projected_pass(angle_deg=95.0)
    blinded = MetricsStream(
        t_ms=stream.t_ms,
        x_px=np.full_like(stream.x_px, np.nan),
        y_px=np.full_like(stream.y_px, np.nan),
        angle_deg=stream.angle_deg,
        dist_mm=stream.dist_mm,
        valid=stream.valid,
    )
    blind_projection = Projection(
        s_mm=np.full_like(projection.s_mm, np.nan),
        d_mm=np.full_like(projection.d_mm, np.nan),
        segment=np.full_like(projection.segment, -1),
    )

    violations = per_sample_violations(blind_projection, blinded, gridded, exercise)

    assert not violations["trajectory"].any()
    assert not violations["speed"].any()
    assert violations["angle"].all()


def test_violations_and_the_score_agree_on_which_side_of_the_bound_a_value_is() -> None:
    # The two look at different granularities — a sample against a cell median — but on a pass
    # that holds one value the whole way they must reach the same verdict.
    exercise = make_exercise()
    projection, stream, gridded = projected_pass(angle_deg=95.0)

    violations = per_sample_violations(projection, stream, gridded, exercise)
    score = score_pass(gridded, exercise)

    assert violations["angle"].all()
    assert score.by_name("angle").score == pytest.approx(0.0)


def test_a_projection_and_a_stream_of_different_lengths_are_rejected() -> None:
    projection, stream, gridded = projected_pass()
    shorter = Projection(
        s_mm=projection.s_mm[:-1].copy(),
        d_mm=projection.d_mm[:-1].copy(),
        segment=projection.segment[:-1].copy(),
    )

    with pytest.raises(ValueError, match="same length"):
        per_sample_violations(shorter, stream, gridded, make_exercise())
