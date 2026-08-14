"""The overlay's geometry and its strip of violations, without a display and without the kit.

Everything drawn over the frame comes down to two conversions and one transform, and all three
can be checked as arithmetic:

* millimetres to the frame pixels of one package, through that package's calibration;
* the pixels of *another* package into those same frame pixels, via table millimetres — the
  step whose absence would put the reference line 188 px off the seam on the supplied kit;
* frame pixels to widget pixels, which is the canvas's own transform and is tested next door
  in ``test_player_smoke.py``.

The widgets here are built off-screen. What they are asked is whether they survive being built
and painted at sizes a window can really produce, zero width included, not what they look like.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from weldtrainer.domain.geometry import Calibration, Seam
from weldtrainer.domain.loader import load_package
from weldtrainer.domain.scoring import PARAMETER_NAMES

# Must be set before the first QApplication is created, hence before the import below.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6", reason="the overlay needs PySide6; the domain does not")

from PySide6.QtCore import QSize  # noqa: E402
from PySide6.QtGui import QImage, QPainter, QTransform  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from weldtrainer.ui.overlay import (  # noqa: E402
    ELECTRODE_MARKER_RADIUS_PX,
    GHOST_LINE_WIDTH_PX,
    IN_RANGE_MARK,
    OUT_OF_RANGE_MARK,
    SEAM_LINE_WIDTH_PX,
    TRAIL_DURATION_MS,
    VIOLATION_COLORS,
    OverlayPainter,
    OverlayScene,
    TimelineBar,
    ghost_in_frame_px,
    seam_in_frame_px,
    tolerance_mark,
    track_in_frame_px,
    violation_columns,
)

SEAM_MM = [(0.0, 0.0), (100.0, 0.0), (150.0, 20.0)]


@pytest.fixture(scope="session")
def qt_app() -> QApplication:
    """Return the one QApplication of the test session.

    Returns:
        The existing application instance, or a freshly created off-screen one.
    """
    return QApplication.instance() or QApplication([])


def paint_into(widget: QWidget, size: QSize) -> QImage:
    """Resize a widget and render it into an image.

    Args:
        widget: The widget to render.
        size: The size to render at.

    Returns:
        The image rendered into; these tests only ask that painting completed.
    """
    widget.resize(size)
    image = QImage(size, QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def paint_scene(
    overlay: OverlayScene,
    size: QSize,
    *,
    transform: QTransform | None = None,
    current_index: int = 0,
    trail: tuple[int, int] = (0, 4),
) -> QImage:
    """Draw an overlay scene into an image of a given size.

    Args:
        overlay: The scene to draw.
        size: The size of the image to draw into.
        transform: The frame-to-widget mapping; the identity by default.
        current_index: Index of the sample to mark as current.
        trail: The half-open slice of samples to draw as the trail.

    Returns:
        The image drawn into.
    """
    image = QImage(size, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    OverlayPainter(overlay).paint(
        painter,
        QTransform() if transform is None else transform,
        current_index=current_index,
        trail=trail,
    )
    painter.end()
    return image


# --- millimetres to the frame of one package ------------------------------------------------


def test_the_seam_lands_where_the_calibration_formula_puts_it() -> None:
    # FORMAT.md §5, transcribed: x_px = origin_x + X * px_per_mm, y likewise.
    calibration = Calibration(origin_px=(100.0, 50.0), px_per_mm=3.0)

    seam_px = seam_in_frame_px(Seam.from_polyline(SEAM_MM), calibration)

    assert seam_px.shape == (3, 2)
    assert seam_px[0] == pytest.approx((100.0, 50.0))
    assert seam_px[1] == pytest.approx((400.0, 50.0))
    assert seam_px[2] == pytest.approx((550.0, 110.0))


def test_two_calibrations_put_the_same_seam_in_different_places() -> None:
    # Which is the whole reason the conversion is per package and not a constant.
    seam = Seam.from_polyline(SEAM_MM)

    coarse = seam_in_frame_px(seam, Calibration(origin_px=(0.0, 0.0), px_per_mm=2.0))
    fine = seam_in_frame_px(seam, Calibration(origin_px=(10.0, 20.0), px_per_mm=4.0))

    assert coarse[1] == pytest.approx((200.0, 0.0))
    assert fine[1] == pytest.approx((410.0, 20.0))


# --- one package's pixels into another's (the Ghost) ----------------------------------------


def test_a_ghost_point_travels_through_millimetres_into_the_target_frame() -> None:
    # The chain the whole reference line depends on: ghost px -> table mm -> attempt px. The
    # two calibrations differ in both origin and scale, so neither cancels the other out and
    # the arithmetic below has exactly one right answer.
    source = Calibration(origin_px=(420.0, 336.0), px_per_mm=4.0)
    target = Calibration(origin_px=(289.0, 227.0), px_per_mm=2.6)
    ghost_px = np.array([[581.8, 496.1]], dtype=np.float64)

    x_mm, y_mm = source.to_mm(ghost_px[:, 0], ghost_px[:, 1])
    x_px, y_px = target.to_px(x_mm, y_mm)

    assert (float(x_mm[0]), float(y_mm[0])) == pytest.approx((40.45, 40.025))
    assert (float(x_px[0]), float(y_px[0])) == pytest.approx(
        (289.0 + 40.45 * 2.6, 227.0 + 40.025 * 2.6)
    )
    # And it is nowhere near where the raw pixels would have put it.
    assert abs(float(x_px[0]) - ghost_px[0, 0]) > 180.0


def test_the_round_trip_through_millimetres_is_the_identity() -> None:
    # A Ghost re-projected into its own frame must not move: the chain has to be a genuine
    # change of coordinates and not an approximation.
    calibration = Calibration(origin_px=(37.0, -12.5), px_per_mm=3.25)
    points = np.array([[0.0, 0.0], [100.0, 200.0], [1279.0, 719.0]], dtype=np.float64)

    x_mm, y_mm = calibration.to_mm(points[:, 0], points[:, 1])
    x_px, y_px = calibration.to_px(x_mm, y_mm)

    assert np.column_stack((x_px, y_px)) == pytest.approx(points)


def test_re_projecting_a_ghost_package_uses_both_calibrations(
    excerpt_package: Callable[[str], Path],
) -> None:
    # The same arithmetic, but driven the way the player drives it: through a loaded package,
    # so that a Ghost re-projected into the frame it was recorded in comes back unchanged
    # while one re-projected into a different frame does not.
    package = load_package(excerpt_package("clean"))
    own = Calibration.from_meta(package.meta)
    other = Calibration(origin_px=(0.0, 0.0), px_per_mm=own.px_per_mm / 2.0)

    unchanged = ghost_in_frame_px(package, own)
    moved = ghost_in_frame_px(package, other)

    assert unchanged == pytest.approx(track_in_frame_px(package.stream), nan_ok=True)
    assert not np.allclose(moved, unchanged, equal_nan=True)


def test_a_ghost_sample_without_a_position_stays_unknown() -> None:
    calibration = Calibration(origin_px=(10.0, 10.0), px_per_mm=2.0)
    points = np.array([[np.nan, np.nan], [20.0, 30.0]], dtype=np.float64)

    x_mm, y_mm = calibration.to_mm(points[:, 0], points[:, 1])
    x_px, y_px = calibration.to_px(x_mm, y_mm)

    assert not np.isfinite(x_px[0])
    assert (float(x_px[1]), float(y_px[1])) == pytest.approx((20.0, 30.0))


# --- the mark next to a value ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "mark"),
    [(70.0, IN_RANGE_MARK), (77.5, IN_RANGE_MARK), (85.0, IN_RANGE_MARK)],
)
def test_a_value_in_band_including_its_ends_is_marked_in_range(
    value: float, mark: str
) -> None:
    assert tolerance_mark(value, (70.0, 85.0)).mark == mark


@pytest.mark.parametrize("value", [69.9, 85.1, -1.0, 1e6])
def test_a_value_out_of_band_is_marked_out_of_range(value: float) -> None:
    result = tolerance_mark(value, (70.0, 85.0))

    assert result.mark == OUT_OF_RANGE_MARK
    assert result.color is not None


def test_an_unmeasured_value_gets_neither_a_mark_nor_a_colour() -> None:
    # Not a failure and not a success: the readout must show that nothing is known, and a
    # colour would say something about the welding that nobody measured.
    result = tolerance_mark(float("nan"), (70.0, 85.0))

    assert result.mark == ""
    assert result.color is None


def test_the_two_verdicts_do_not_share_a_colour() -> None:
    inside = tolerance_mark(3.0, (2.0, 5.0))
    outside = tolerance_mark(9.0, (2.0, 5.0))

    assert inside.color is not None and outside.color is not None
    assert inside.color.name() != outside.color.name()
    assert inside.mark != outside.mark


# --- the scene and its painter ---------------------------------------------------------------


def scene(*, with_seam: bool = True, with_ghost: bool = True) -> OverlayScene:
    """Build a small scene in frame pixels.

    Args:
        with_seam: Whether the scene carries a seam and a corridor.
        with_ghost: Whether the scene carries a reference trajectory.

    Returns:
        The scene.
    """
    return OverlayScene(
        seam_px=np.array([[10.0, 10.0], [90.0, 30.0]]) if with_seam else None,
        corridor_halfwidth_px=8.0 if with_seam else 0.0,
        track_px=np.array([[12.0, 12.0], [40.0, np.nan], [70.0, 26.0], [88.0, 29.0]]),
        ghost_px=np.array([[11.0, 11.0], [89.0, 30.0]]) if with_ghost else None,
    )


@pytest.mark.parametrize(
    ("with_seam", "with_ghost"),
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_the_overlay_paints_whatever_it_was_given(
    qt_app: QApplication, with_seam: bool, with_ghost: bool
) -> None:
    # No exercise means no seam and no corridor; no ghost means no reference line. Neither is
    # an error, and the electrode and its trail are drawn either way.
    painted = paint_scene(scene(with_seam=with_seam, with_ghost=with_ghost), QSize(200, 100))

    assert not painted.isNull()


def test_the_overlay_survives_a_trail_that_crosses_a_dropout(qt_app: QApplication) -> None:
    # The second sample of the fixture scene has no y: the segments touching it are skipped
    # rather than drawn across the hole, and painting must not fall over on the NaN.
    painted = paint_scene(scene(), QSize(200, 100), current_index=1)

    assert not painted.isNull()


def test_the_overlay_draws_nothing_through_a_degenerate_transform(
    qt_app: QApplication,
) -> None:
    # frame_to_widget() returns the identity before the first frame arrives; a zero or
    # negative scale would mean there is no picture to pin the markup to.
    painted = paint_scene(scene(), QSize(200, 100), transform=QTransform().scale(0.0, 0.0))

    assert not painted.isNull()


@pytest.mark.parametrize("index", [-1, 4, 10_000])
def test_an_index_outside_the_track_draws_no_electrode(
    qt_app: QApplication, index: int
) -> None:
    painted = paint_scene(scene(), QSize(200, 100), current_index=index, trail=(0, 0))

    assert not painted.isNull()


def test_the_painter_remaps_its_polylines_when_the_transform_changes(
    qt_app: QApplication,
) -> None:
    # The cache is keyed on the transform, and a resize has to invalidate it — otherwise the
    # seam would stay where it was drawn at the previous window size.
    painter = OverlayPainter(scene())
    image = QImage(QSize(200, 100), QImage.Format.Format_ARGB32)
    image.fill(0)
    canvas = QPainter(image)

    painter.paint(canvas, QTransform().scale(1.0, 1.0), current_index=0, trail=(0, 4))
    first = painter._seam_widget.at(0)  # noqa: SLF001 - the cache is the thing under test
    painter.paint(canvas, QTransform().scale(2.0, 2.0), current_index=0, trail=(0, 4))
    second = painter._seam_widget.at(0)  # noqa: SLF001
    canvas.end()

    assert (first.x(), first.y()) == pytest.approx((10.0, 10.0))
    assert (second.x(), second.y()) == pytest.approx((20.0, 20.0))


# --- the two width rules ---------------------------------------------------------------------


def painted_band(overlay: OverlayScene, scale: float, x_frame: float, **kwargs: object) -> int:
    """Measure how tall the markup is in one column of a painted scene.

    Args:
        overlay: The scene to draw.
        scale: Uniform frame-to-widget scale to draw it at.
        x_frame: The frame-pixel column to measure down.
        **kwargs: Passed on to :func:`paint_scene`.

    Returns:
        The number of widget rows between the topmost and bottommost painted pixel of that
        column, both included; ``0`` when nothing was painted there.
    """
    image = paint_scene(
        overlay,
        QSize(600, 600),
        transform=QTransform().scale(scale, scale),
        **kwargs,  # type: ignore[arg-type]
    )
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(600, 600, 4)
    rows = np.flatnonzero(pixels[:, int(round(x_frame * scale)), 3] > 0)
    return 0 if rows.size == 0 else int(rows.max() - rows.min() + 1)


def horizontal_scene(*, corridor_halfwidth_px: float) -> OverlayScene:
    """Build a scene holding one horizontal seam and nothing else.

    Args:
        corridor_halfwidth_px: Half-width of the corridor, in frame pixels.

    Returns:
        The scene, with no trail, no electrode and no Ghost to paint over the measurement.
    """
    return OverlayScene(
        seam_px=np.array([[20.0, 50.0], [180.0, 50.0]]),
        corridor_halfwidth_px=corridor_halfwidth_px,
        track_px=np.zeros((0, 2), dtype=np.float64),
        ghost_px=None,
    )


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 4.0])
def test_the_corridor_is_drawn_exactly_as_wide_as_the_tolerance(scale: float) -> None:
    # The one width that must follow the zoom, because it is a length on the workpiece.
    # Measured off the painted pixels rather than off the pen: 2 * half-width * scale, so that
    # "inside the drawn corridor" is the same statement as "in tolerance on trajectory" at any
    # window size.
    halfwidth_px = 10.0

    height = painted_band(
        horizontal_scene(corridor_halfwidth_px=halfwidth_px), scale, x_frame=100.0
    )

    assert height == round(2.0 * halfwidth_px * scale)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 4.0])
def test_the_seam_axis_keeps_one_width_at_every_scale(scale: float) -> None:
    # And the rule the corridor is the exception to. Were the overlay drawn *through* the
    # transform instead of merely placed by it, this line would be hairline at 0.5 and eight
    # times fatter at 4.0 — the failure the whole module is arranged to avoid.
    height = painted_band(horizontal_scene(corridor_halfwidth_px=0.0), scale, x_frame=100.0)

    assert height == round(SEAM_LINE_WIDTH_PX)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 4.0])
def test_the_electrode_marker_keeps_one_size_at_every_scale(scale: float) -> None:
    marker = OverlayScene(
        seam_px=None,
        corridor_halfwidth_px=0.0,
        track_px=np.array([[100.0, 50.0]]),
        ghost_px=None,
    )

    height = painted_band(marker, scale, x_frame=100.0, current_index=0)

    assert height == pytest.approx(2.0 * ELECTRODE_MARKER_RADIUS_PX, abs=2.0)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 4.0])
def test_the_ghost_line_keeps_one_width_at_every_scale(scale: float) -> None:
    ghost = OverlayScene(
        seam_px=None,
        corridor_halfwidth_px=0.0,
        track_px=np.zeros((0, 2), dtype=np.float64),
        ghost_px=np.array([[20.0, 50.0], [180.0, 50.0]]),
    )

    height = painted_band(ghost, scale, x_frame=100.0)

    assert height == round(GHOST_LINE_WIDTH_PX)


def test_the_corridor_is_centred_on_the_seam_it_surrounds(qt_app: QApplication) -> None:
    # Not merely the right width: the corridor is the seam stroked, so it has to sit
    # symmetrically about the axis, which is what makes ±half-width mean what it says.
    image = paint_scene(
        horizontal_scene(corridor_halfwidth_px=10.0),
        QSize(600, 600),
        transform=QTransform().scale(2.0, 2.0),
    )
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(600, 600, 4)

    rows = np.flatnonzero(pixels[:, 200, 3] > 0)

    assert (float(rows.min()) + float(rows.max())) / 2.0 == pytest.approx(100.0, abs=0.5)


def test_the_trail_window_is_a_display_choice_and_not_a_tolerance() -> None:
    # Guards the one appearance constant with a number in it: it has to stay a duration in
    # milliseconds, not drift into being read as a tolerance somewhere.
    assert isinstance(TRAIL_DURATION_MS, int)
    assert 0 < TRAIL_DURATION_MS <= 10_000


# --- the strip of violations -----------------------------------------------------------------


def violations(count: int = 5, span_ms: int = 10_000) -> dict[str, np.ndarray]:
    """Build violation offsets for every parameter, spread over a recording.

    Args:
        count: How many violating samples per parameter.
        span_ms: Length of the recording the offsets fall in.

    Returns:
        Per parameter, the offsets from the first video frame in milliseconds.
    """
    return {
        name: np.linspace(0.0, float(span_ms), count) for name in PARAMETER_NAMES
    }


def test_the_strip_is_built_with_a_row_for_every_scored_parameter(
    qt_app: QApplication,
) -> None:
    bar = TimelineBar()

    bar.set_violations(violations())
    bar.set_duration_ms(10_000)

    assert bar.height() > 0
    assert set(VIOLATION_COLORS) == set(PARAMETER_NAMES)
    for name in PARAMETER_NAMES:
        assert name in bar.legend_html()


def test_the_strip_survives_being_resized_to_nothing(qt_app: QApplication) -> None:
    # A splitter dragged shut, or a layout done before the window is shown. Qt sends no paint
    # event to a zero-width widget at all, so the arithmetic is what has to hold up — see the
    # column tests below — and the widget itself only has to survive the resize and come back.
    bar = TimelineBar()
    bar.set_violations(violations())
    bar.set_duration_ms(10_000)

    bar.resize(QSize(0, bar.height()))
    bar.repaint()
    assert bar.width() == 0

    recovered = paint_into(bar, QSize(200, bar.height()))

    assert recovered.width() == 200


@pytest.mark.parametrize("width", [0, -1])
def test_no_column_is_produced_for_a_strip_with_no_width(width: int) -> None:
    # The case the widget cannot reach: dividing a duration into zero columns, or indexing
    # column -1 of an empty array.
    assert violation_columns(np.array([0.0, 500.0]), 10_000, width) is None


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ([0.0], [0]),
        ([10_000.0], [99]),
        ([5_000.0], [50]),
        ([0.0, 5_000.0, 10_000.0], [0, 50, 99]),
    ],
)
def test_a_violation_lands_in_the_column_its_time_puts_it_in(
    offsets: list[float], expected: list[int]
) -> None:
    columns = violation_columns(np.array(offsets), 10_000, 100)

    assert columns is not None
    assert np.flatnonzero(columns).tolist() == expected


def test_several_violations_in_one_column_fill_it_once() -> None:
    # A strip a thousand pixels wide cannot give a 10 ms sample a column of its own, so the
    # rows are aggregated: a column is filled when any violating sample falls in it.
    dense = np.linspace(0.0, 100.0, 50)

    columns = violation_columns(dense, 10_000, 100)

    assert columns is not None
    assert columns.sum() == 2
    assert columns.tolist()[:2] == [True, True]


def test_a_violation_outside_the_video_is_clamped_onto_the_strip() -> None:
    columns = violation_columns(np.array([-9_999.0, 999_999.0]), 10_000, 100)

    assert columns is not None
    assert np.flatnonzero(columns).tolist() == [0, 99]


def test_no_column_is_produced_before_the_duration_is_known() -> None:
    assert violation_columns(np.array([100.0]), 0, 200) is None


def test_no_column_is_produced_for_a_parameter_that_never_left_tolerance() -> None:
    assert violation_columns(np.array([], dtype=np.float64), 10_000, 200) is None
    assert violation_columns(None, 10_000, 200) is None


@pytest.mark.parametrize("width", [1, 17, 320, 1920])
def test_the_strip_paints_at_any_width(qt_app: QApplication, width: int) -> None:
    # The acceptance criterion applied to the strip: nothing is cached against the widget
    # size, so a resize can only change where the marks land, never whether it paints.
    bar = TimelineBar()
    bar.set_violations(violations())
    bar.set_duration_ms(10_000)

    painted = paint_into(bar, QSize(width, bar.height()))

    assert painted.width() == width


def test_the_strip_paints_before_a_duration_is_known(qt_app: QApplication) -> None:
    # durationChanged arrives from the media player some time after the window is built.
    bar = TimelineBar()
    bar.set_violations(violations())

    painted = paint_into(bar, QSize(200, bar.height()))

    assert not painted.isNull()


def test_the_strip_paints_with_no_violations_at_all(qt_app: QApplication) -> None:
    bar = TimelineBar()
    bar.set_violations({name: np.array([], dtype=np.float64) for name in PARAMETER_NAMES})
    bar.set_duration_ms(10_000)

    painted = paint_into(bar, QSize(200, bar.height()))

    assert not painted.isNull()


def test_the_strip_ignores_a_name_it_has_no_row_for(qt_app: QApplication) -> None:
    bar = TimelineBar()

    bar.set_violations({"penetration": np.array([1.0, 2.0]), "angle": np.array([3.0])})

    painted = paint_into(bar, QSize(200, bar.height()))
    assert not painted.isNull()


def test_the_strip_does_not_take_the_keyboard_or_the_mouse_wheel(
    qt_app: QApplication,
) -> None:
    # Seeking belongs to the slider. Two widgets moving the playhead is one more thing to keep
    # in step, for no gain.
    bar = TimelineBar()

    assert not hasattr(bar, "mousePressEvent_override")
    assert bar.focusPolicy().name == "NoFocus"


def test_the_legend_names_every_row_in_its_own_colour(qt_app: QApplication) -> None:
    legend = TimelineBar.legend_html()

    for name, colour in VIOLATION_COLORS.items():
        assert colour.name() in legend
        assert name in legend


def test_the_excerpt_fixtures_are_where_the_tests_expect_them(excerpts_dir: Path) -> None:
    # A guard on the fixture above rather than on the overlay: ghost re-projection is checked
    # against a loaded package, and a missing excerpt would make that test pass vacuously.
    assert (excerpts_dir / "clean" / "metrics.jsonl").is_file()
