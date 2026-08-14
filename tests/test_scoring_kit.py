"""Scoring the complete data kit against the kit's own ``exercise.json``.

The kit ships outside the repository, so these tests skip when it is not present. They pin the
three packages to measured scores, and they carry the acceptance criterion of §6: the same
code, handed an edited configuration, produces a different score.

Nothing here builds an exercise by hand — the configuration comes from the file every time,
edited through :meth:`pydantic.BaseModel.model_copy` where a test needs it changed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from weldtrainer.domain.geometry import Calibration, Projection, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, grid_pass
from weldtrainer.domain.loader import load_exercise, load_package
from weldtrainer.domain.models import Exercise, MetricsStream
from weldtrainer.domain.scoring import PARAMETER_NAMES, per_sample_violations, score_pass

PACKAGES = ("ghost_01", "attempt_01", "attempt_02")


def kit_exercise(kit_dir: Path) -> Exercise:
    """Load the exercise of the kit.

    Args:
        kit_dir: The kit directory.

    Returns:
        The parsed ``exercise.json``.
    """
    return load_exercise(kit_dir / "exercise.json")


def projected_package(
    kit_dir: Path, name: str
) -> tuple[Projection, MetricsStream, GriddedPass]:
    """Load one package of the kit, project it and reduce it onto the grid.

    Args:
        kit_dir: The kit directory.
        name: Package directory name.

    Returns:
        The projection, the stream and the gridded pass.
    """
    seam = Seam.from_polyline(kit_exercise(kit_dir).seam_polyline_mm)
    package = load_package(kit_dir / name)
    calibration = Calibration.from_meta(package.meta)
    x_mm, y_mm = calibration.to_mm(package.stream.x_px, package.stream.y_px)
    projection = project_to_seam(x_mm, y_mm, seam)
    gridded = grid_pass(projection, package.stream, SeamGrid.over(seam))
    return projection, package.stream, gridded


def gridded_package(kit_dir: Path, name: str) -> GriddedPass:
    """Load one package of the kit, project it and reduce it onto the grid.

    Args:
        kit_dir: The kit directory.
        name: Package directory name.

    Returns:
        The gridded pass.
    """
    return projected_package(kit_dir, name)[2]


@pytest.mark.parametrize(
    ("name", "trajectory", "angle", "distance", "speed", "total"),
    [
        ("ghost_01", 1.000000, 1.000000, 1.000000, 0.963542, 0.992708),
        ("attempt_01", 0.984386, 0.911518, 1.000000, 0.811953, 0.935586),
        ("attempt_02", 1.000000, 0.984221, 1.000000, 0.795273, 0.955110),
    ],
)
def test_each_package_scores_the_measured_value(
    kit_dir: Path,
    name: str,
    trajectory: float,
    angle: float,
    distance: float,
    speed: float,
    total: float,
) -> None:
    # The instructor's own pass does not score 1.0 on speed: the reference is a recording of
    # a human being, not of the tolerance band.
    score = score_pass(gridded_package(kit_dir, name), kit_exercise(kit_dir))

    assert score.by_name("trajectory").score == pytest.approx(trajectory, abs=1e-6)
    assert score.by_name("angle").score == pytest.approx(angle, abs=1e-6)
    assert score.by_name("distance").score == pytest.approx(distance, abs=1e-6)
    assert score.by_name("speed").score == pytest.approx(speed, abs=1e-6)
    assert score.total == pytest.approx(total, abs=1e-6)


@pytest.mark.parametrize(
    ("name", "trajectory", "angle", "distance", "speed"),
    [
        ("ghost_01", 99.9327, 99.9327, 99.9327, 99.9327),
        ("attempt_01", 100.0000, 100.0000, 100.0000, 100.0000),
        ("attempt_02", 100.0000, 98.9590, 98.9590, 99.4795),
    ],
)
def test_each_package_reports_the_share_of_the_seam_it_could_be_judged_on(
    kit_dir: Path,
    name: str,
    trajectory: float,
    angle: float,
    distance: float,
    speed: float,
) -> None:
    # ghost_01 stops 0.129 mm short of the end; attempt_02 loses its angle and rangefinder
    # for two cells, and the cell it crossed during the 490 ms stream gap has no speed.
    score = score_pass(gridded_package(kit_dir, name), kit_exercise(kit_dir))

    assert score.by_name("trajectory").coverage * 100.0 == pytest.approx(trajectory, abs=1e-4)
    assert score.by_name("angle").coverage * 100.0 == pytest.approx(angle, abs=1e-4)
    assert score.by_name("distance").coverage * 100.0 == pytest.approx(distance, abs=1e-4)
    assert score.by_name("speed").coverage * 100.0 == pytest.approx(speed, abs=1e-4)


@pytest.mark.parametrize("name", PACKAGES)
def test_the_in_range_length_never_exceeds_the_covered_length(kit_dir: Path, name: str) -> None:
    score = score_pass(gridded_package(kit_dir, name), kit_exercise(kit_dir))

    for parameter in score.parameters:
        assert 0.0 <= parameter.in_range_mm <= parameter.covered_mm
        assert parameter.covered_mm <= parameter.seam_length_mm
        assert parameter.seam_length_mm == pytest.approx(192.129244, abs=1e-6)
        assert 0.0 <= parameter.score <= 1.0
    assert 0.0 <= score.total <= 1.0


def test_the_speed_of_the_cell_crossed_during_the_dropout_is_left_out_of_the_score(
    kit_dir: Path,
) -> None:
    # Before the fix that cell reported 100 mm/s against a band of 1.5..4.0 and counted as
    # a full millimetre of failure; now it is unknown and leaves the denominator, which is
    # worth 0.4139 points of the speed score.
    exercise = kit_exercise(kit_dir)
    gridded = gridded_package(kit_dir, "attempt_02")
    cell = 40

    score = score_pass(gridded, exercise)
    with_the_fabricated_speed = gridded.covered("speed_mm_s").copy()
    with_the_fabricated_speed[cell] = True
    width = gridded.grid.width_mm
    as_before = score.by_name("speed").in_range_mm / float(
        width[with_the_fabricated_speed].sum()
    )

    assert gridded.traversed_unsampled[cell]
    assert score.by_name("speed").score * 100.0 == pytest.approx(79.5273, abs=1e-4)
    assert as_before * 100.0 == pytest.approx(79.1134, abs=1e-4)


# --- acceptance criterion §6: editing the config changes the score --------------------------


def test_moving_the_weight_onto_the_speed_changes_the_total_without_touching_code(
    kit_dir: Path,
) -> None:
    exercise = kit_exercise(kit_dir)
    gridded = gridded_package(kit_dir, "attempt_01")

    as_shipped = score_pass(gridded, exercise)
    speed_heavy = score_pass(
        gridded,
        exercise.model_copy(
            update={
                "weights": {
                    "trajectory": 0.0667,
                    "angle": 0.0667,
                    "distance": 0.0667,
                    "speed": 0.8,
                }
            }
        ),
    )

    # Speed is this attempt's worst parameter, so weighting it drags the total towards it.
    assert as_shipped.total == pytest.approx(0.935586, abs=1e-6)
    assert speed_heavy.total < as_shipped.total
    assert speed_heavy.total == pytest.approx(0.842635, abs=1e-6)
    # Only the weights moved: every parameter score is what it was.
    for name in ("trajectory", "angle", "distance", "speed"):
        assert speed_heavy.by_name(name).score == pytest.approx(as_shipped.by_name(name).score)


def test_narrowing_the_angle_range_lowers_the_angle_score(kit_dir: Path) -> None:
    exercise = kit_exercise(kit_dir)
    gridded = gridded_package(kit_dir, "attempt_01")

    as_shipped = score_pass(gridded, exercise)
    narrowed = score_pass(gridded, exercise.model_copy(update={"angle_range_deg": (75.0, 80.0)}))

    assert narrowed.by_name("angle").score < as_shipped.by_name("angle").score
    assert narrowed.total < as_shipped.total
    assert narrowed.by_name("angle").coverage == pytest.approx(
        as_shipped.by_name("angle").coverage
    )


def test_widening_the_speed_range_past_every_measurement_scores_exactly_one(
    kit_dir: Path,
) -> None:
    exercise = kit_exercise(kit_dir)

    for name in PACKAGES:
        score = score_pass(
            gridded_package(kit_dir, name),
            exercise.model_copy(update={"speed_range_mm_s": (0.0, 1000.0)}),
        )

        assert score.by_name("speed").score == pytest.approx(1.0)


def test_the_weights_of_the_kit_sum_to_one_so_the_normalisation_is_a_no_op(
    kit_dir: Path,
) -> None:
    # The normalisation exists for configs that do not add up; on the shipped one it must be
    # invisible, or the numbers above would not be the plain weighted sum they claim to be.
    exercise = kit_exercise(kit_dir)
    assert sum(exercise.weights.values()) == pytest.approx(1.0)

    for name in PACKAGES:
        score = score_pass(gridded_package(kit_dir, name), exercise)

        plain_sum = float(
            np.sum(
                [
                    parameter.weight * parameter.score
                    for parameter in score.parameters
                    if np.isfinite(parameter.score)
                ]
            )
        )
        assert score.total == pytest.approx(plain_sum, abs=1e-12)


# --- per-sample violations on the kit -------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "samples", "trajectory", "angle", "distance", "speed"),
    [
        ("ghost_01", 5638, 0, 0, 0, 396),
        ("attempt_01", 7655, 99, 560, 273, 2446),
        ("attempt_02", 5457, 0, 75, 0, 1115),
    ],
)
def test_each_package_flags_the_measured_number_of_out_of_tolerance_samples(
    kit_dir: Path,
    name: str,
    samples: int,
    trajectory: int,
    angle: int,
    distance: int,
    speed: int,
) -> None:
    # The instructor's own pass is out of the speed band on 396 samples and nowhere else: the
    # reference is a recording of a person, not of the tolerance corridor.
    projection, stream, gridded = projected_package(kit_dir, name)

    violations = per_sample_violations(projection, stream, gridded, kit_exercise(kit_dir))

    assert len(stream) == samples
    counts = {key: int(flags.sum()) for key, flags in violations.items()}
    assert counts == {
        "trajectory": trajectory,
        "angle": angle,
        "distance": distance,
        "speed": speed,
    }
    for flags in violations.values():
        assert flags.shape == (samples,)


@pytest.mark.parametrize("name", PACKAGES)
def test_no_unmeasured_sample_is_ever_flagged(kit_dir: Path, name: str) -> None:
    # The rule that separates "the welder was wrong" from "nobody knows": every flagged sample
    # must carry a finite value of the quantity it was flagged on.
    projection, stream, gridded = projected_package(kit_dir, name)
    measured = {
        "trajectory": projection.d_mm,
        "angle": stream.angle_deg,
        "distance": stream.dist_mm,
    }

    violations = per_sample_violations(projection, stream, gridded, kit_exercise(kit_dir))

    for key, values in measured.items():
        assert np.isfinite(values[violations[key]]).all(), key


def test_the_one_sample_without_a_speed_in_attempt_02_is_not_flagged(kit_dir: Path) -> None:
    # Cell 40 was crossed during the 490 ms hole in the stream and has no speed. Exactly one
    # sample points at it — a noise excursion from before the hole — and it must come back
    # unflagged rather than be judged against a duration nobody measured.
    projection, stream, gridded = projected_package(kit_dir, "attempt_02")
    cell = 40

    violations = per_sample_violations(projection, stream, gridded, kit_exercise(kit_dir))

    in_the_crossed_cell = gridded.grid.cell_of(projection.s_mm) == cell
    assert gridded.traversed_unsampled[cell]
    assert np.isnan(gridded.speed_mm_s[cell])
    assert in_the_crossed_cell.sum() == 1
    assert not violations["speed"][in_the_crossed_cell].any()


@pytest.mark.parametrize("name", PACKAGES)
def test_widening_every_band_past_the_data_leaves_no_violation(kit_dir: Path, name: str) -> None:
    # The same acceptance criterion as the scores above, one level down: the flags come out of
    # the config too, so a config nothing can fail produces nothing to draw.
    projection, stream, gridded = projected_package(kit_dir, name)
    permissive = kit_exercise(kit_dir).model_copy(
        update={
            "corridor_halfwidth_mm": 1000.0,
            "angle_range_deg": (0.0, 360.0),
            "dist_range_mm": (0.0, 1000.0),
            "speed_range_mm_s": (0.0, 1000.0),
        }
    )

    violations = per_sample_violations(projection, stream, gridded, permissive)

    for key in PARAMETER_NAMES:
        assert not violations[key].any(), key
