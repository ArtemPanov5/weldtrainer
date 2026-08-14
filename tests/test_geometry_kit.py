"""Geometry against the complete data kit.

The kit ships outside the repository, so these tests skip when it is not present — that is
the situation in CI. Locally they are the check that the synthetic maths still behaves on
real recordings: the ranges of ``s`` and ``d``, the share of the pass that stays inside the
tolerance corridor, and the one genuine backtrack in ``attempt_01``.

Note where the tolerance corridor is applied: geometry hands back a signed ``d`` and the test
compares it against ``corridor_halfwidth_mm`` itself. The geometry layer never reads that
value — deciding what counts as good welding belongs to scoring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from weldtrainer.domain.geometry import (
    Calibration,
    Projection,
    Seam,
    find_backtracks,
    project_to_seam,
)
from weldtrainer.domain.loader import load_exercise, load_package
from weldtrainer.domain.models import LoadedPackage

SEAM_LENGTH_MM = 192.129244
THRESHOLDS_MM = (1.5, 2.0, 3.0, 5.0)


def kit_seam(kit_dir: Path) -> Seam:
    """Build the seam of the kit exercise.

    Args:
        kit_dir: The kit directory.

    Returns:
        The seam described by ``exercise.json``.
    """
    return Seam.from_polyline(load_exercise(kit_dir / "exercise.json").seam_polyline_mm)


def project_package(kit_dir: Path, name: str) -> tuple[LoadedPackage, Projection]:
    """Load one package of the kit and project it onto the seam.

    Args:
        kit_dir: The kit directory.
        name: Package directory name.

    Returns:
        The loaded package and its projection.
    """
    package = load_package(kit_dir / name)
    calibration = Calibration.from_meta(package.meta)
    x_mm, y_mm = calibration.to_mm(package.stream.x_px, package.stream.y_px)
    return package, project_to_seam(x_mm, y_mm, kit_seam(kit_dir))


def test_kit_seam_length_matches_the_measured_polyline(kit_dir: Path) -> None:
    seam = kit_seam(kit_dir)

    assert seam.length_mm == pytest.approx(SEAM_LENGTH_MM, abs=1e-6)
    assert seam.segment_length_mm.shape == (3,)
    assert seam.vertex_s_mm[0] == 0.0


@pytest.mark.parametrize(
    ("name", "s_min", "s_max", "d_min", "d_max", "share_inside"),
    [
        ("ghost_01", 0.38, 191.92, -1.12, 1.08, 100.00),
        ("attempt_01", 0.00, 192.05, -2.27, 4.66, 98.71),
        ("attempt_02", 0.05, 192.13, -2.06, 2.00, 100.00),
    ],
)
def test_projection_of_each_package_stays_within_the_measured_envelope(
    kit_dir: Path,
    name: str,
    s_min: float,
    s_max: float,
    d_min: float,
    d_max: float,
    share_inside: float,
) -> None:
    exercise = load_exercise(kit_dir / "exercise.json")
    _, projection = project_package(kit_dir, name)

    inside = np.abs(projection.d_mm) <= exercise.corridor_halfwidth_mm

    assert float(projection.s_mm.min()) == pytest.approx(s_min, abs=0.01)
    assert float(projection.s_mm.max()) == pytest.approx(s_max, abs=0.01)
    assert float(projection.d_mm.min()) == pytest.approx(d_min, abs=0.01)
    assert float(projection.d_mm.max()) == pytest.approx(d_max, abs=0.01)
    assert float(np.mean(inside) * 100.0) == pytest.approx(share_inside, abs=0.01)


@pytest.mark.parametrize("name", ["ghost_01", "attempt_01", "attempt_02"])
def test_every_kit_sample_lands_on_the_seam(kit_dir: Path, name: str) -> None:
    seam = kit_seam(kit_dir)
    package, projection = project_package(kit_dir, name)

    # The loader leaves no non-finite coordinate in any of the three packages, so every
    # sample must project; nothing may sit outside the seam either, since s is clamped.
    assert len(projection) == len(package.stream)
    assert np.all(np.isfinite(projection.s_mm))
    assert np.all(np.isfinite(projection.d_mm))
    assert np.all(projection.segment >= 0)
    assert np.all((projection.s_mm >= 0.0) & (projection.s_mm <= seam.length_mm))


@pytest.mark.parametrize(
    ("name", "expected"), [("ghost_01", 0), ("attempt_01", 1), ("attempt_02", 0)]
)
def test_backtrack_count_per_package(kit_dir: Path, name: str, expected: int) -> None:
    package, projection = project_package(kit_dir, name)

    found = find_backtracks(projection.s_mm, package.stream.t_ms)

    assert len(found) == expected


def test_the_single_backtrack_of_the_first_attempt_is_measured_exactly(kit_dir: Path) -> None:
    package, projection = project_package(kit_dir, "attempt_01")

    found = find_backtracks(projection.s_mm, package.stream.t_ms)

    assert len(found) == 1
    backtrack = found[0]
    assert backtrack.depth_mm == pytest.approx(12.61, abs=0.01)
    assert backtrack.duration_ms == 8470
    assert backtrack.depth_mm == pytest.approx(backtrack.s_peak_mm - backtrack.s_lowest_mm)
    # The brief quotes s_peak ~118.5 and s_lowest ~105.9; measured they are 1.03 mm higher.
    # Everything else about this stretch reproduces the brief exactly (depth to 0.01 mm,
    # duration to the millisecond, both ends of the s range to 0.01 mm), and s never comes
    # within 1 mm of 105.9 anywhere in the dip, so the parametrisation is not in doubt.
    assert backtrack.s_peak_mm == pytest.approx(119.54, abs=0.01)
    assert backtrack.s_lowest_mm == pytest.approx(106.93, abs=0.01)


@pytest.mark.parametrize("min_depth_mm", THRESHOLDS_MM)
def test_the_backtrack_is_the_same_at_every_plausible_threshold(
    kit_dir: Path, min_depth_mm: float
) -> None:
    package, projection = project_package(kit_dir, "attempt_01")

    found = find_backtracks(projection.s_mm, package.stream.t_ms, min_depth_mm=min_depth_mm)

    assert found == find_backtracks(projection.s_mm, package.stream.t_ms)
    assert len(found) == 1
