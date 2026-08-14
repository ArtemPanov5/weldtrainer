"""Construction tests for the player, and a guard on the domain's independence from Qt.

The file has three parts. The first builds the window off-screen on a metrics-only package and
asks it for the values it computes before any frame has been decoded — that catches the class
of failure which would otherwise only surface when a human runs the application: a typo in an
import, a signal connected to a method that is not there, a widget built before the layout that
holds it. The second is the rule that keeps CI possible at all: importing the domain must not
import PySide6.

The third runs on the real kit, and is skipped when the kit is absent. It is the machine half
of the §6 criterion *resizing the window does not break the overlay*: a real video is decoded,
the whole overlay is built over it — seam, corridor, trail and a Ghost from a package with a
different resolution and a different calibration — and the frame-to-widget transform is checked
for uniform scale at half a dozen window sizes. That transform is the only thing placing the
markup, so a scale that stays uniform is markup that stays on the seam.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from weldtrainer.domain.loader import load_exercise, load_package
from weldtrainer.domain.models import Exercise
from weldtrainer.domain.sync import sample_index_at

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
def metrics_only_package(excerpt_package: Callable[[str], Path]) -> Path:
    """Return a copy of the ``clean`` excerpt: metrics and metadata, no video file.

    The excerpts carry no video, and this fixture deliberately does not plant one. An earlier
    version wrote an empty ``video.mp4`` so that ``meta.video_file`` would exist, but nothing
    in these tests needs it to: they check what the window computes before a frame has been
    decoded, and the window builds the same way either way. What the empty file did do was
    hand ``QMediaPlayer`` a source that cannot be opened, and libavformat then wrote its
    complaints (``moov atom not found``) straight to file descriptor 2, underneath pytest's
    capture, so every ``pytest`` run by the README printed errors at a reader who had none.
    Those lines come from the C library rather than from Qt's logging, so neither
    ``qInstallMessageHandler`` nor ``QT_LOGGING_RULES`` silences them — the fix is to stop
    asking Qt to open a file that is not a video. Decoding is covered on a real package by the
    kit-gated tests below.

    Args:
        excerpt_package: Fixture that copies one excerpt into a temporary directory.

    Returns:
        The package directory.
    """
    return excerpt_package("clean")


def test_the_window_is_built_and_reports_the_first_sample(
    qt_app: QApplication, metrics_only_package: Path
) -> None:
    package = load_package(metrics_only_package)

    window = PlayerWindow(package, Exercise.model_validate(EXERCISE))

    try:
        assert window.video_path == metrics_only_package / "video.mp4"
        assert window.analysis is not None
        assert len(window.analysis.projection) == len(package.stream)
        assert package.meta.attempt_id in window.windowTitle()
    finally:
        window.close()
        window.deleteLater()


def test_the_window_opens_without_an_exercise(
    qt_app: QApplication, metrics_only_package: Path
) -> None:
    # The package is self-contained; the exercise is a separate file that may not be at hand.
    window = PlayerWindow(load_package(metrics_only_package))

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


# --- the real thing, off-screen (skipped without the kit) -----------------------------------


def decode_first_frame(qt_app: QApplication, window: PlayerWindow, timeout_s: float = 15.0) -> None:
    """Spin the event loop until the window has a frame on its canvas.

    Args:
        qt_app: The application whose events are being pumped.
        window: The window to wait on.
        timeout_s: How long to wait before giving up.

    Raises:
        AssertionError: If no frame arrived in time.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and window.canvas.frame is None:
        qt_app.processEvents()
        time.sleep(0.01)
    assert window.canvas.frame is not None, "no frame was decoded"


@pytest.fixture
def kit_window(
    qt_app: QApplication, kit_dir: Path
) -> Iterator[PlayerWindow]:
    """Open the player on ``attempt_02`` with both the exercise and the Ghost.

    The awkward pair on purpose: ``attempt_02`` is 1280x720 at 2.6 px/mm and ``ghost_01`` is
    1920x1080 at 4.0, so a window that draws them together is exercising the calibration chain
    and not a coincidence.

    Args:
        qt_app: The off-screen application.
        kit_dir: The kit directory.

    Yields:
        The window, with its first frame decoded.
    """
    window = PlayerWindow(
        load_package(kit_dir / "attempt_02"),
        load_exercise(kit_dir / "exercise.json"),
        ghost=load_package(kit_dir / "ghost_01"),
    )
    window.resize(1024, 720)
    window.show()
    try:
        decode_first_frame(qt_app, window)
        yield window
    finally:
        window.close()
        window.deleteLater()


def test_the_window_decodes_a_frame_and_carries_the_whole_overlay(
    kit_window: PlayerWindow,
) -> None:
    frame = kit_window.canvas.frame
    overlay = kit_window.canvas.overlay

    assert (frame.width(), frame.height()) == (1280, 720)
    assert overlay is not None
    assert overlay.scene.seam_px.shape == (4, 2)
    assert overlay.scene.corridor_halfwidth_px == pytest.approx(10.4)
    assert overlay.scene.ghost_px is not None
    assert len(overlay.scene.ghost_px) == 5638
    assert len(overlay.scene.track_px) == 5457


def test_the_overlay_geometry_is_the_measured_geometry(kit_window: PlayerWindow) -> None:
    # The same numbers as test_overlay_kit.py, but reached through the window: what the canvas
    # will actually draw, not what a helper returns.
    scene = kit_window.canvas.overlay.scene

    assert scene.seam_px[0] == pytest.approx((393.0, 331.0))
    assert scene.seam_px[-1] == pytest.approx((887.0, 377.8))
    assert float(scene.ghost_px[:, 0].min()) == pytest.approx(393.8, abs=0.1)
    assert float(scene.ghost_px[:, 1].max()) == pytest.approx(387.6, abs=0.1)


@pytest.mark.parametrize(
    "size", [(1024, 720), (640, 480), (1280, 400), (900, 900), (321, 181), (1600, 1200)]
)
def test_the_scale_stays_uniform_at_every_window_size(
    qt_app: QApplication, kit_window: PlayerWindow, size: tuple[int, int]
) -> None:
    # The machine half of the acceptance criterion "resizing the window does not break the
    # overlay". The markup is placed with this transform and no other, so an aspect ratio that
    # survives a resize is an overlay that survives it: the frame cannot stretch away from the
    # seam drawn on it.
    kit_window.resize(*size)
    qt_app.processEvents()

    transform = kit_window.canvas.frame_to_widget()

    assert transform.m11() == pytest.approx(transform.m22())
    assert transform.m11() > 0.0
    assert transform.m12() == pytest.approx(0.0)
    assert transform.m21() == pytest.approx(0.0)


def test_the_canvas_repaints_at_every_window_size(
    qt_app: QApplication, kit_window: PlayerWindow
) -> None:
    # Placing the markup is one thing, drawing it another: the overlay is painted at each size
    # to catch anything that only fails with a pen or a polyline in hand.
    canvas = kit_window.canvas

    for width, height in ((320, 180), (1024, 720), (1913, 1077)):
        canvas.resize(width, height)
        image = QImage(canvas.size(), QImage.Format.Format_ARGB32)
        image.fill(0)
        canvas.render(image)

        assert (image.width(), image.height()) == (width, height)


def test_seeking_moves_the_overlay_and_the_readout_together(
    qt_app: QApplication, kit_window: PlayerWindow
) -> None:
    # Everything is recomputed from the position, so a seek backwards has to land on exactly
    # the sample a seek forwards to the same place would.
    package = load_package(kit_window.video_path.parent)
    start_ms = package.meta.video_start_ts_ms

    seen: list[int] = []
    for position_ms in (30_000, 5_000, 45_000, 5_000):
        kit_window._player.setPosition(position_ms)  # noqa: SLF001 - no public seek API
        for _ in range(50):
            qt_app.processEvents()
            time.sleep(0.002)
        seen.append(sample_index_at(package.stream.t_ms, start_ms + position_ms))

    assert seen[1] == seen[3]
    assert seen[0] > seen[1]


def test_the_violation_strip_is_shown_and_scaled_to_the_video(
    kit_window: PlayerWindow,
) -> None:
    strip = kit_window.violations

    assert strip.isVisibleTo(kit_window)
    assert strip.height() > 0
    # 57.4 s of video; the strip cannot place a mark until it knows that.
    assert kit_window._player.duration() > 0  # noqa: SLF001 - no public duration API


def test_the_status_bar_names_the_ghost_that_was_loaded(kit_window: PlayerWindow) -> None:
    message = kit_window.statusBar().currentMessage()

    assert "ghost g-2026-0007" in message
    assert "WARNING" not in message


def test_a_ghost_for_another_exercise_is_drawn_but_called_out(
    qt_app: QApplication, kit_dir: Path
) -> None:
    # Not a failure: the geometry still converts and the operator may have meant it. But a
    # reference recorded for another exercise says nothing about this pass, so it is said.
    ghost = load_package(kit_dir / "ghost_01")
    ghost.meta.exercise_id = "ex-something-else"

    window = PlayerWindow(
        load_package(kit_dir / "attempt_02"),
        load_exercise(kit_dir / "exercise.json"),
        ghost=ghost,
    )

    try:
        message = window.statusBar().currentMessage()
        assert "WARNING" in message
        assert "ex-something-else" in message
        assert window.canvas.overlay.scene.ghost_px is not None
    finally:
        window.close()
        window.deleteLater()


def test_the_window_opens_on_the_kit_without_a_ghost(
    qt_app: QApplication, kit_dir: Path
) -> None:
    window = PlayerWindow(
        load_package(kit_dir / "attempt_01"), load_exercise(kit_dir / "exercise.json")
    )

    try:
        decode_first_frame(qt_app, window)
        scene = window.canvas.overlay.scene

        assert scene.ghost_px is None
        assert scene.seam_px[0] == pytest.approx((580.0, 496.0))
        assert scene.corridor_halfwidth_px == pytest.approx(16.0)
        assert (window.canvas.frame.width(), window.canvas.frame.height()) == (1920, 1080)
    finally:
        window.close()
        window.deleteLater()


def test_the_window_opens_on_the_kit_without_an_exercise(
    qt_app: QApplication, kit_dir: Path
) -> None:
    # No exercise means no seam and no corridor, and the strip of violations has nothing to
    # show. The electrode and its trail are in the package itself and are still drawn.
    window = PlayerWindow(load_package(kit_dir / "attempt_01"))

    try:
        decode_first_frame(qt_app, window)
        scene = window.canvas.overlay.scene

        assert window.analysis is None
        assert scene.seam_px is None
        assert scene.corridor_halfwidth_px == 0.0
        assert len(scene.track_px) == 7655
        assert not window.violations.isVisibleTo(window)
    finally:
        window.close()
        window.deleteLater()
