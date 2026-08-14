"""One construction test for the player, and a guard on the domain's independence from Qt.

A window cannot be exercised in CI, so this file does not try to. What it does catch is the
class of failure that would otherwise only appear when a human runs the application: a typo in
an import, a signal connected to a method that is not there, a widget built before the layout
that holds it. The window is created off-screen, asked for the values it computes without a
video decoder, and thrown away.

The other half of the file is the rule that keeps CI possible at all: importing the domain
must not import PySide6.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from weldtrainer.domain.loader import load_package
from weldtrainer.domain.models import Exercise

# Must be set before the first QApplication is created, hence before the import below.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6", reason="the player needs PySide6; the domain does not")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from weldtrainer.ui.player import PlayerWindow, VideoCanvas  # noqa: E402

EXERCISE: dict[str, object] = {
    "exercise_id": "ex-line-01",
    "title": "Straight seam, test fixture",
    "seam_polyline_mm": [[0.0, 0.0], [200.0, 0.0]],
    "corridor_halfwidth_mm": 4.0,
    "angle_range_deg": [70.0, 85.0],
    "dist_range_mm": [2.0, 5.0],
    "speed_range_mm_s": [1.5, 4.0],
    "weights": {"trajectory": 0.3, "angle": 0.25, "distance": 0.25, "speed": 0.2},
    "score_rule": "share_of_length_in_range",
}


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    """Return the one QApplication of the test session.

    Returns:
        The existing application instance, or a freshly created off-screen one.
    """
    return QApplication.instance() or QApplication([])


@pytest.fixture
def package_with_video(excerpt_package: Callable[[str], Path]) -> Path:
    """Return a copy of the ``clean`` excerpt that also carries a video file.

    The excerpts are metrics only, and the player needs ``meta.video_file`` to exist. An empty
    file is enough: the player must build its window and its readout before a single frame has
    been decoded, and this way the test does not ship a video.

    Args:
        excerpt_package: Fixture that copies one excerpt into a temporary directory.

    Returns:
        The package directory.
    """
    package = excerpt_package("clean")
    package.joinpath("video.mp4").write_bytes(b"")
    return package


def test_the_window_is_built_and_reports_the_first_sample(
    qt_app: QApplication, package_with_video: Path
) -> None:
    package = load_package(package_with_video)

    window = PlayerWindow(package, Exercise.model_validate(EXERCISE))

    try:
        assert window.video_path == package_with_video / "video.mp4"
        assert window.analysis is not None
        assert len(window.analysis.projection) == len(package.stream)
        assert package.meta.attempt_id in window.windowTitle()
    finally:
        window.close()
        window.deleteLater()


def test_the_window_opens_without_an_exercise(
    qt_app: QApplication, package_with_video: Path
) -> None:
    # The package is self-contained; the exercise is a separate file that may not be at hand.
    window = PlayerWindow(load_package(package_with_video))

    try:
        assert window.analysis is None
    finally:
        window.close()
        window.deleteLater()


def test_a_missing_video_does_not_stop_the_window_from_being_built(
    qt_app: QApplication, excerpt_package: Callable[[str], Path]
) -> None:
    # Whether to open a window at all is the command line's decision; the window itself must
    # not fall over on a package whose video never arrived.
    package = load_package(excerpt_package("clean"))

    window = PlayerWindow(package)

    try:
        assert not window.video_path.is_file()
    finally:
        window.close()
        window.deleteLater()


def test_the_canvas_scales_a_frame_in_proportion_and_centres_it(qt_app: QApplication) -> None:
    canvas = VideoCanvas()
    canvas.resize(800, 800)
    frame = QImage(1920, 1080, QImage.Format.Format_RGB32)
    frame.fill(Qt.GlobalColor.darkGray)

    canvas.set_frame(frame)
    transform = canvas.frame_to_widget()

    # 800 / 1920 is the binding ratio, and the letterbox is split evenly top and bottom.
    assert transform.m11() == pytest.approx(800.0 / 1920.0)
    assert transform.m11() == pytest.approx(transform.m22())
    assert transform.dx() == pytest.approx(0.0)
    assert transform.dy() == pytest.approx((800.0 - 1080.0 * 800.0 / 1920.0) / 2.0)
    corner = transform.map(canvas.frame.rect().bottomRight())
    assert corner.x() <= canvas.width()
    assert corner.y() <= canvas.height()


def test_the_canvas_transform_follows_a_resize(qt_app: QApplication) -> None:
    # The acceptance criterion behind painting the frame by hand: the mapping the overlay will
    # use is recomputed from the current size, never cached.
    canvas = VideoCanvas()
    frame = QImage(1280, 720, QImage.Format.Format_RGB32)
    frame.fill(Qt.GlobalColor.darkGray)
    canvas.set_frame(frame)

    canvas.resize(640, 360)
    half = canvas.frame_to_widget()
    canvas.resize(1280, 720)
    full = canvas.frame_to_widget()

    assert half.m11() == pytest.approx(0.5)
    assert full.m11() == pytest.approx(1.0)
    assert (full.dx(), full.dy()) == (pytest.approx(0.0), pytest.approx(0.0))


def test_an_empty_canvas_maps_with_the_identity(qt_app: QApplication) -> None:
    canvas = VideoCanvas()
    canvas.resize(400, 300)

    assert canvas.frame is None
    assert canvas.frame_to_widget().isIdentity()


def test_the_domain_imports_without_pyside6() -> None:
    # Qt in the domain would make every test above a prerequisite of every test below it.
    script = (
        "import sys;"
        "sys.modules['PySide6'] = None;"
        "import weldtrainer.domain.loader, weldtrainer.domain.grid,"
        " weldtrainer.domain.scoring, weldtrainer.domain.sync;"
        "assert not [m for m in sys.modules if m.startswith('PySide6.')]"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
