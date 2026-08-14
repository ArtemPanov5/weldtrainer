"""The overlay's geometry on the real kit, in real frame pixels.

Two numbers decide whether the markup is honest, and both are checked here against the kit
rather than against a fixture:

* the seam, converted from millimetres through each package's own calibration, has to land on
  the weld visible in that package's video;
* the Ghost, carried from its own frame into ``attempt_02``'s through table millimetres, has
  to land on the same seam — the two recordings differ in resolution, scale and origin, so the
  step is the difference between a reference line and a decoration.

No Qt is involved: everything below is the arithmetic of ``FORMAT.md`` §5. The tests skip when
the kit is not present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from weldtrainer.domain.geometry import Calibration, Seam
from weldtrainer.domain.loader import load_exercise, load_package

pytest.importorskip("PySide6", reason="the overlay needs PySide6; the domain does not")

from weldtrainer.ui.overlay import (  # noqa: E402
    ghost_in_frame_px,
    seam_in_frame_px,
    track_in_frame_px,
)

GHOST_IN_ATTEMPT_02_X = (393.8, 886.5)
"""Measured bounds of the re-projected Ghost along x, in ``attempt_02``'s frame pixels."""

GHOST_IN_ATTEMPT_02_Y = (331.1, 387.6)
"""Measured bounds of the re-projected Ghost along y, in ``attempt_02``'s frame pixels."""


@pytest.mark.parametrize(
    ("name", "origin_px", "px_per_mm", "vertices", "halfwidth_px"),
    [
        (
            "ghost_01",
            (420.0, 336.0),
            4.0,
            [(580.0, 496.0), (860.0, 556.0), (1100.0, 584.0), (1340.0, 568.0)],
            16.0,
        ),
        (
            "attempt_01",
            (420.0, 336.0),
            4.0,
            [(580.0, 496.0), (860.0, 556.0), (1100.0, 584.0), (1340.0, 568.0)],
            16.0,
        ),
        (
            "attempt_02",
            (289.0, 227.0),
            2.6,
            [(393.0, 331.0), (575.0, 370.0), (731.0, 388.2), (887.0, 377.8)],
            10.4,
        ),
    ],
)
def test_the_seam_lands_on_the_measured_pixels_of_each_package(
    kit_dir: Path,
    name: str,
    origin_px: tuple[float, float],
    px_per_mm: float,
    vertices: list[tuple[float, float]],
    halfwidth_px: float,
) -> None:
    # The same seam in millimetres, three different sets of pixels: attempt_02 was recorded at
    # 1280x720 and 2.6 px/mm, the other two at 1920x1080 and 4.0.
    exercise = load_exercise(kit_dir / "exercise.json")
    package = load_package(kit_dir / name)
    calibration = Calibration.from_meta(package.meta)

    seam_px = seam_in_frame_px(Seam.from_polyline(exercise.seam_polyline_mm), calibration)

    assert calibration.origin_px == pytest.approx(origin_px)
    assert calibration.px_per_mm == pytest.approx(px_per_mm)
    assert seam_px == pytest.approx(np.array(vertices), abs=1e-6)
    assert exercise.corridor_halfwidth_mm * calibration.px_per_mm == pytest.approx(
        halfwidth_px
    )


@pytest.mark.parametrize("name", ["ghost_01", "attempt_01", "attempt_02"])
def test_the_seam_lies_inside_the_frame_it_is_drawn_on(kit_dir: Path, name: str) -> None:
    # A seam converted with the wrong calibration would leave the picture; this is the cheap
    # standing check that it does not.
    exercise = load_exercise(kit_dir / "exercise.json")
    package = load_package(kit_dir / name)
    width, height = package.meta.video_resolution

    seam_px = seam_in_frame_px(
        Seam.from_polyline(exercise.seam_polyline_mm), Calibration.from_meta(package.meta)
    )

    assert (seam_px[:, 0] >= 0.0).all() and (seam_px[:, 0] <= width).all()
    assert (seam_px[:, 1] >= 0.0).all() and (seam_px[:, 1] <= height).all()


def test_the_ghost_re_projected_onto_attempt_02_lands_on_its_seam(kit_dir: Path) -> None:
    # The trap of the whole task. ghost_01 is 1920x1080 at 4.0 px/mm with origin (420, 336);
    # attempt_02 is 1280x720 at 2.6 px/mm with origin (289, 227). Carried through table
    # millimetres the reference falls along the seam; taken as raw pixels it would sit 188 px
    # away from it, outside the corridor and, at the far end, outside the frame.
    ghost = load_package(kit_dir / "ghost_01")
    attempt = load_package(kit_dir / "attempt_02")

    points = ghost_in_frame_px(ghost, Calibration.from_meta(attempt.meta))

    assert points.shape == (len(ghost.stream), 2)
    assert np.isfinite(points).all()
    assert float(points[:, 0].min()) == pytest.approx(GHOST_IN_ATTEMPT_02_X[0], abs=0.1)
    assert float(points[:, 0].max()) == pytest.approx(GHOST_IN_ATTEMPT_02_X[1], abs=0.1)
    assert float(points[:, 1].min()) == pytest.approx(GHOST_IN_ATTEMPT_02_Y[0], abs=0.1)
    assert float(points[:, 1].max()) == pytest.approx(GHOST_IN_ATTEMPT_02_Y[1], abs=0.1)


def test_the_re_projected_ghost_stays_inside_attempt_02s_frame(kit_dir: Path) -> None:
    ghost = load_package(kit_dir / "ghost_01")
    attempt = load_package(kit_dir / "attempt_02")
    width, height = attempt.meta.video_resolution

    points = ghost_in_frame_px(ghost, Calibration.from_meta(attempt.meta))

    assert (width, height) == (1280, 720)
    assert (points[:, 0] >= 0.0).all() and (points[:, 0] <= width).all()
    assert (points[:, 1] >= 0.0).all() and (points[:, 1] <= height).all()


def test_the_first_ghost_sample_follows_the_documented_chain(kit_dir: Path) -> None:
    # Spelled out sample by sample, because this is the number the design note quotes:
    # 581.8, 496.1 px in ghost_01 -> 40.450, 40.025 mm -> 394.2, 331.1 px in attempt_02.
    ghost = load_package(kit_dir / "ghost_01")
    attempt = load_package(kit_dir / "attempt_02")
    source = Calibration.from_meta(ghost.meta)

    x_mm, y_mm = source.to_mm(ghost.stream.x_px[:1], ghost.stream.y_px[:1])
    points = ghost_in_frame_px(ghost, Calibration.from_meta(attempt.meta))

    assert (float(ghost.stream.x_px[0]), float(ghost.stream.y_px[0])) == pytest.approx(
        (581.8, 496.1)
    )
    assert (float(x_mm[0]), float(y_mm[0])) == pytest.approx((40.450, 40.025), abs=1e-3)
    assert points[0] == pytest.approx((394.2, 331.1), abs=0.1)


def test_skipping_the_millimetre_step_misses_the_seam_by_a_visible_margin(
    kit_dir: Path,
) -> None:
    # The counter-example, kept as a test so the regression would be caught rather than
    # merely looked at: dropping the Ghost's own pixels onto attempt_02 is out by 188 px, and
    # the far end of the reference leaves a 1280 px wide frame altogether.
    ghost = load_package(kit_dir / "ghost_01")
    attempt = load_package(kit_dir / "attempt_02")

    correct = ghost_in_frame_px(ghost, Calibration.from_meta(attempt.meta))
    naive = track_in_frame_px(ghost.stream)

    assert float(np.abs(naive[0, 0] - correct[0, 0])) == pytest.approx(187.6, abs=0.5)
    assert float(naive[:, 0].max()) > attempt.meta.video_resolution[0]


def test_a_package_re_projected_onto_itself_does_not_move(kit_dir: Path) -> None:
    # The chain is a change of coordinates, not a fit: composed with its own inverse it is the
    # identity, to the last bit that float64 allows.
    ghost = load_package(kit_dir / "ghost_01")

    points = ghost_in_frame_px(ghost, Calibration.from_meta(ghost.meta))

    assert points == pytest.approx(track_in_frame_px(ghost.stream), abs=1e-9, nan_ok=True)
