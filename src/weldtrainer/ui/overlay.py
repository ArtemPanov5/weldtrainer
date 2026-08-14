"""The markup drawn over the video frame, and the strip of violations under it (§3.1b).

Four things are drawn on the picture — the seam and its tolerance corridor, the electrode with
a fading trail, the instructor's whole trajectory, and nothing else — plus a thin timeline that
says *when* the pass left tolerance. Three decisions shape the whole module.

**Everything is drawn in widget coordinates; the transform only maps points.** The tempting
version is ``painter.setTransform(canvas.frame_to_widget())`` followed by drawing in frame
pixels, and it is wrong: that transform scales pen widths, marker radii and glyphs along with
the geometry, so the same overlay comes out hairline in a small window and fat in a large one.
Here :meth:`~PySide6.QtGui.QTransform.map` places the points and every width is a number of
screen pixels. The overlay stays pinned to the frame because it is the same transform the frame
was painted with — which is the machine half of the acceptance criterion "resizing the window
does not break the overlay".

**The corridor is the one exception**, and deliberately: its half-width is a physical length on
the workpiece, so it *must* scale with the picture. It is drawn as the seam polyline stroked
with a pen ``2 * corridor_halfwidth`` wide with round caps and joins. That is not an
approximation of the corridor — the set of points within ``w`` of a polyline *is* that polyline
stroked by a round pen of width ``2w``, which is exactly the ``d_mm`` of
:func:`~weldtrainer.domain.geometry.project_to_seam` (distance to the nearest point of the
polyline, vertices included). "Inside the drawn corridor" and "in tolerance on trajectory" are
therefore the same statement, and cannot come apart at a bend.

**The Ghost is re-projected through millimetres.** Calibration is an attribute of a recording,
not of the system (``FORMAT.md`` §5): the instructor's pixels belong to the instructor's camera.
On the supplied kit, dropping the Ghost's own ``x_px`` onto ``attempt_02`` misses by 188 pixels
— the two recordings differ in both origin and scale — so the chain is always
*ghost pixels → table millimetres → attempt pixels*. See :func:`ghost_in_frame_px`.

No tolerance is invented here. Every bound comes from
:func:`~weldtrainer.domain.scoring.parameter_bounds`, so the colour of a number on screen and
the score in the report are decided by the same line of code. The constants below are
appearance — widths, durations, opacities — and each says why it is what it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget

from weldtrainer.domain.geometry import Calibration, Seam
from weldtrainer.domain.models import LoadedPackage, MetricsStream
from weldtrainer.domain.scoring import PARAMETER_NAMES

TRAIL_DURATION_MS: Final[int] = 5000
"""How much of the recent past the fading trail shows, in milliseconds.

An appearance parameter, not a tolerance: no number in ``exercise.json`` says how long a trail
should be. It is chosen against the motion in the kit, where the pass advances at roughly
3.5 mm/s. Five seconds spans about 18 mm of seam — a tenth of its length — which is enough to
read the direction of travel and the wobble of the electrode at a glance. Two seconds was tried
first and covered under 4 % of the seam, which on screen is a dozen pixels: correct, but it
reads as a dot rather than as a trail. At the nominal 100 Hz this is about 500 samples, still
small enough that drawing them with a per-segment opacity costs nothing per frame.
"""

SEAM_LINE_WIDTH_PX: Final[float] = 1.5
"""Width of the seam axis, in **screen** pixels — thin enough to read as an axis, not a band."""

GHOST_LINE_WIDTH_PX: Final[float] = 2.0
"""Width of the instructor's trajectory, in screen pixels; drawn under the attempt's trail."""

TRAIL_LINE_WIDTH_PX: Final[float] = 2.5
"""Width of the attempt's trail, in screen pixels — a shade heavier than the Ghost, because it
is the line the operator is actually looking at."""

ELECTRODE_MARKER_RADIUS_PX: Final[float] = 5.0
"""Radius of the current-position marker, in screen pixels. Fixed on screen rather than on the
workpiece: it marks *where to look*, so it must stay legible when the window is small."""

CORRIDOR_ALPHA: Final[int] = 48
"""Opacity of the corridor fill, 0..255. Low enough that the weld bead stays visible through
it — the corridor is a reference, and hiding what it is drawn over would defeat the point."""

GHOST_ALPHA: Final[int] = 150
"""Opacity of the Ghost trajectory, 0..255. Clearly present, clearly not the live line."""

TRAIL_MIN_ALPHA: Final[int] = 25
"""Opacity of the oldest trail segment, 0..255 — nearly gone, which is what makes the trail
show direction without a separate arrow."""

TRAIL_MAX_ALPHA: Final[int] = 255
"""Opacity of the newest trail segment, 0..255."""

SEAM_COLOR: Final[QColor] = QColor(255, 205, 60)
"""Amber: the exercise geometry. Readable over both the dark plate and the bright arc."""

CORRIDOR_COLOR: Final[QColor] = QColor(255, 205, 60, CORRIDOR_ALPHA)
"""The corridor, in the seam's own colour — it is the same object, given a width."""

GHOST_COLOR: Final[QColor] = QColor(120, 200, 255, GHOST_ALPHA)
"""Cold blue: the instructor's pass, deliberately unlike the warm live colours."""

TRAIL_COLOR: Final[QColor] = QColor(0, 230, 120)
"""Green: the attempt's own path. Its opacity is set per segment, so no alpha here."""

ELECTRODE_COLOR: Final[QColor] = QColor(255, 255, 255)
"""White: the electrode right now. The one thing on the frame that is never translucent."""

IN_RANGE_COLOR: Final[QColor] = QColor(22, 130, 62)
"""Green for a value inside its tolerance, in the readout under the frame."""

OUT_OF_RANGE_COLOR: Final[QColor] = QColor(198, 40, 40)
"""Red for a value outside its tolerance."""

IN_RANGE_MARK: Final[str] = "✓"
"""Printed next to an in-tolerance value. Colour alone is not an answer: it survives neither a
projector nor colour-blindness, and this readout is what gets demonstrated."""

OUT_OF_RANGE_MARK: Final[str] = "✗"
"""Printed next to an out-of-tolerance value."""

VIOLATION_COLORS: Final[dict[str, QColor]] = {
    "trajectory": QColor(255, 145, 0),
    "angle": QColor(66, 165, 245),
    "distance": QColor(186, 104, 200),
    "speed": QColor(239, 83, 80),
}
"""One colour per scored parameter, for the rows of :class:`TimelineBar`. Four hues far enough
apart to be told apart at four pixels tall."""

TIMELINE_ROW_HEIGHT_PX: Final[int] = 4
"""Height of one parameter's row in the violation strip, in screen pixels."""

TIMELINE_ROW_GAP_PX: Final[int] = 1
"""Blank pixels between two rows of the violation strip, so the rows do not merge into a band."""

TIMELINE_TRACK_COLOR: Final[QColor] = QColor(128, 128, 128, 60)
"""Background of an empty row. A neutral grey with alpha, so the strip reads the same on a
light and on a dark desktop theme without asking which one is in use."""


@dataclass(frozen=True, slots=True)
class ToleranceMark:
    """How one live value should be annotated in the readout.

    Attributes:
        mark: :data:`IN_RANGE_MARK`, :data:`OUT_OF_RANGE_MARK`, or an empty string when the
            value was not measured at all.
        color: Colour for the value, or ``None`` to leave the label whatever colour the
            desktop theme gave it — which is what "nothing is known" should look like.
    """

    mark: str
    color: QColor | None


UNKNOWN_MARK: Final[ToleranceMark] = ToleranceMark("", None)
"""The verdict on a value that was never measured: no mark, no colour, no blame."""


def tolerance_mark(value: float, bounds: tuple[float, float]) -> ToleranceMark:
    """Decide how a live value should be annotated against its tolerance band.

    Args:
        value: The measured value, possibly ``NaN``.
        bounds: The inclusive band, from
            :func:`~weldtrainer.domain.scoring.parameter_bounds` and from nowhere else.

    Returns:
        The mark and colour to show. ``NaN`` yields :data:`UNKNOWN_MARK`: an unmeasured value
        is not a failure, and must not be painted as one.
    """
    if not np.isfinite(value):
        return UNKNOWN_MARK
    low, high = bounds
    if low <= value <= high:
        return ToleranceMark(IN_RANGE_MARK, IN_RANGE_COLOR)
    return ToleranceMark(OUT_OF_RANGE_MARK, OUT_OF_RANGE_COLOR)


def seam_in_frame_px(seam: Seam, calibration: Calibration) -> np.ndarray:
    """Convert the seam polyline into the pixels of one package's frame.

    Args:
        seam: The exercise seam, in table millimetres.
        calibration: The calibration of the package being played.

    Returns:
        ``(M, 2)`` ``float64`` vertices in frame pixels.
    """
    x_px, y_px = calibration.to_px(seam.points_mm[:, 0], seam.points_mm[:, 1])
    return np.column_stack((x_px, y_px))


def track_in_frame_px(stream: MetricsStream) -> np.ndarray:
    """Return the electrode track of a package in its own frame pixels.

    No conversion is involved and none is wanted: ``FORMAT.md`` §4 records ``x_px``/``y_px``
    in the pixels of that package's own ``video.mp4``, which is the frame being painted.

    Args:
        stream: The metrics of the package being played.

    Returns:
        ``(N, 2)`` ``float64`` positions in frame pixels; rows are ``NaN`` where the sample
        carried no usable position.
    """
    return np.column_stack((stream.x_px, stream.y_px))


def ghost_in_frame_px(ghost: LoadedPackage, target: Calibration) -> np.ndarray:
    """Re-project the instructor's trajectory into another package's frame.

    The Ghost is a separate recording with its own calibration, and its pixels do not carry
    over. ``FORMAT.md`` §5 is explicit about why: the table and camera can be reoriented
    between sessions, so ``px_per_mm`` and ``origin_px`` belong to a recording rather than to
    the system. The route between two recordings is therefore the thing they do share — the
    table, in millimetres::

        ghost x_px, y_px --(ghost calibration).to_mm--> table mm
                         --(attempt calibration).to_px--> attempt frame px

    On the kit this is the difference between a reference line lying along the seam and one
    lying 188 px away from it: ``ghost_01`` is 1920x1080 at 4.0 px/mm with origin (420, 336),
    ``attempt_02`` is 1280x720 at 2.6 px/mm with origin (289, 227).

    Args:
        ghost: The loaded reference package.
        target: The calibration of the package being played.

    Returns:
        ``(N, 2)`` ``float64`` positions in the target's frame pixels; rows are ``NaN`` where
        the Ghost sample carried no usable position.
    """
    source = Calibration.from_meta(ghost.meta)
    x_mm, y_mm = source.to_mm(ghost.stream.x_px, ghost.stream.y_px)
    x_px, y_px = target.to_px(x_mm, y_mm)
    return np.column_stack((x_px, y_px))


@dataclass(frozen=True, slots=True)
class OverlayScene:
    """Everything drawn over the frame, expressed once in the frame's own pixels.

    Millimetres-to-frame-pixels does not depend on the size of the window, so it is done once
    when the package is opened; per frame there is only frame-pixels-to-widget-pixels, which
    is a single :class:`~PySide6.QtGui.QTransform`. The Ghost alone is thousands of points,
    and recomputing its calibration chain thirty times a second would be pure waste.

    Attributes:
        seam_px: ``(M, 2)`` seam vertices, or ``None`` when no exercise was supplied.
        corridor_halfwidth_px: Tolerance half-width in **frame** pixels; ``0.0`` without an
            exercise. It is a frame-pixel length rather than a screen-pixel one precisely
            because it has to scale with the picture.
        track_px: ``(N, 2)`` electrode positions of the attempt, sample for sample.
        ghost_px: ``(G, 2)`` reference positions already re-projected into this frame, or
            ``None`` when no Ghost was supplied.
    """

    seam_px: np.ndarray | None
    corridor_halfwidth_px: float
    track_px: np.ndarray
    ghost_px: np.ndarray | None


class OverlayPainter:
    """Draws an :class:`OverlayScene` onto a frame that has already been painted.

    Holds one piece of state, and only as a cache: the seam and the Ghost mapped into widget
    coordinates, keyed on the transform that produced them. They are rebuilt when the window
    is resized and reused on every frame in between, which is what keeps a 5638-point
    reference line off the per-frame budget. Nothing about *what* is drawn is cached.
    """

    def __init__(self, scene: OverlayScene) -> None:
        """Prepare a painter for one scene.

        Args:
            scene: The frame-pixel geometry to draw.
        """
        self._scene = scene
        self._seam_frame = _polygon(scene.seam_px)
        self._ghost_frame = _polygon(scene.ghost_px)
        self._key: tuple[float, float, float] | None = None
        self._seam_widget: QPolygonF | None = None
        self._ghost_widget: QPolygonF | None = None

    @property
    def scene(self) -> OverlayScene:
        """The scene this painter draws."""
        return self._scene

    def paint(
        self,
        painter: QPainter,
        transform: QTransform,
        *,
        current_index: int,
        trail: tuple[int, int],
    ) -> None:
        """Draw the whole overlay, in widget coordinates.

        Painted back to front, so that the most immediate thing is never hidden: corridor,
        Ghost, seam axis, trail, electrode.

        The seam axis goes *over* the Ghost rather than under it. A good reference pass runs
        along the axis — which is the point of it — so drawing the Ghost last hides the very
        line the operator is judging both of them against.

        Args:
            painter: The canvas painter, with the frame already drawn.
            transform: The frame-to-widget mapping the frame was drawn with.
            current_index: Index of the sample nearest the displayed frame, or ``-1`` when
                the stream has none.
            trail: The ``(lo, hi)`` half-open slice of samples behind the current moment, as
                :func:`~weldtrainer.domain.sync.sample_range` returns it.
        """
        scale = transform.m11()
        if scale <= 0.0:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        self._refresh_mapped(transform)

        self._draw_corridor(painter, scale)
        self._draw_ghost(painter)
        self._draw_seam(painter)
        self._draw_trail(painter, transform, trail)
        self._draw_electrode(painter, transform, current_index)
        painter.restore()

    # --- the layers -------------------------------------------------------------------

    def _draw_corridor(self, painter: QPainter, scale: float) -> None:
        """Stroke the seam with a pen as wide as the tolerance corridor.

        The one place a width is allowed to follow the zoom: the corridor is a length on the
        workpiece, so it has to grow with the picture or it would stop meaning 4 mm. Round
        caps and joins are not cosmetic either — they are what makes the stroked region equal
        to "every point within the half-width of the polyline", vertices included.

        Args:
            painter: The canvas painter.
            scale: Widget pixels per frame pixel.
        """
        if self._seam_widget is None or self._scene.corridor_halfwidth_px <= 0.0:
            return
        painter.setPen(
            QPen(
                CORRIDOR_COLOR,
                2.0 * self._scene.corridor_halfwidth_px * scale,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolyline(self._seam_widget)

    def _draw_seam(self, painter: QPainter) -> None:
        """Draw the seam axis itself, at a width fixed in screen pixels.

        Args:
            painter: The canvas painter.
        """
        if self._seam_widget is None:
            return
        painter.setPen(
            QPen(
                SEAM_COLOR,
                SEAM_LINE_WIDTH_PX,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolyline(self._seam_widget)

    def _draw_ghost(self, painter: QPainter) -> None:
        """Draw the instructor's trajectory end to end, translucent and under the seam axis.

        Args:
            painter: The canvas painter.
        """
        if self._ghost_widget is None:
            return
        painter.setPen(
            QPen(
                GHOST_COLOR,
                GHOST_LINE_WIDTH_PX,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPolyline(self._ghost_widget)

    def _draw_trail(
        self, painter: QPainter, transform: QTransform, trail: tuple[int, int]
    ) -> None:
        """Draw the last :data:`TRAIL_DURATION_MS` of the pass, fading into the past.

        Segment by segment rather than as one polyline, because the opacity is what carries
        the direction of travel. A segment with a non-finite endpoint is skipped rather than
        bridged: drawing a straight line across a dropout would invent a path the tracker
        never reported.

        Args:
            painter: The canvas painter.
            transform: The frame-to-widget mapping.
            trail: The ``(lo, hi)`` half-open slice of samples to draw.
        """
        low, high = trail
        points = self._scene.track_px[low:high]
        if points.shape[0] < 2:
            return

        widget = transform.map(_polygon(points))
        known = np.isfinite(points).all(axis=1)
        segments = points.shape[0] - 1
        pen = QPen(
            QColor(TRAIL_COLOR),
            TRAIL_LINE_WIDTH_PX,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
        )
        for index in range(segments):
            if not (known[index] and known[index + 1]):
                continue
            share = (index + 1) / segments
            colour = QColor(TRAIL_COLOR)
            colour.setAlpha(
                round(TRAIL_MIN_ALPHA + share * (TRAIL_MAX_ALPHA - TRAIL_MIN_ALPHA))
            )
            pen.setColor(colour)
            painter.setPen(pen)
            painter.drawLine(widget[index], widget[index + 1])

    def _draw_electrode(
        self, painter: QPainter, transform: QTransform, current_index: int
    ) -> None:
        """Mark where the electrode is on the displayed frame.

        Args:
            painter: The canvas painter.
            transform: The frame-to-widget mapping.
            current_index: Index of the sample nearest the frame, or ``-1``.
        """
        track = self._scene.track_px
        if current_index < 0 or current_index >= track.shape[0]:
            return
        point = track[current_index]
        if not np.isfinite(point).all():
            return

        centre = transform.map(QPointF(float(point[0]), float(point[1])))
        painter.setPen(QPen(ELECTRODE_COLOR, 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(centre, ELECTRODE_MARKER_RADIUS_PX, ELECTRODE_MARKER_RADIUS_PX)
        painter.drawPoint(centre)

    # --- the cache --------------------------------------------------------------------

    def _refresh_mapped(self, transform: QTransform) -> None:
        """Re-map the static polylines if the frame-to-widget mapping has changed.

        Args:
            transform: The current frame-to-widget mapping. Only its scale and translation
                are compared, because :meth:`~weldtrainer.ui.player.VideoCanvas.frame_to_widget`
                produces nothing else.
        """
        key = (transform.m11(), transform.dx(), transform.dy())
        if key == self._key:
            return
        self._key = key
        self._seam_widget = None if self._seam_frame is None else transform.map(self._seam_frame)
        self._ghost_widget = (
            None if self._ghost_frame is None else transform.map(self._ghost_frame)
        )


class TimelineBar(QWidget):
    """A thin strip showing *when* in the recording each parameter left its tolerance.

    One row per scored parameter, in :data:`~weldtrainer.domain.scoring.PARAMETER_NAMES`
    order, each in its own colour. A single sample is 10 ms and a strip is a thousand pixels
    wide, so a sample cannot have a pixel of its own: the rows are aggregated by pixel column,
    and a column is filled when **any** violating sample falls in it. Under-reporting would be
    the worse error — a strip that hides a violation is worse than one that shows a fault as
    slightly wider than it was.

    The strip is deliberately not interactive. Seeking belongs to the slider below it; two
    widgets that both move the playhead is one more thing to keep in step for no gain.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty strip.

        Args:
            parent: Parent widget, if any.
        """
        super().__init__(parent)
        self._offsets_ms: dict[str, np.ndarray] = {}
        self._duration_ms: int = 0
        self.setFixedHeight(
            len(PARAMETER_NAMES) * TIMELINE_ROW_HEIGHT_PX
            + (len(PARAMETER_NAMES) - 1) * TIMELINE_ROW_GAP_PX
        )
        self.setToolTip(
            "Where each parameter left tolerance, top to bottom: "
            + ", ".join(PARAMETER_NAMES)
        )

    @staticmethod
    def legend_html() -> str:
        """Return the strip's legend as rich text, coloured from the same table it draws with.

        Returns:
            A one-line HTML fragment naming each row in its own colour.
        """
        swatches = [
            f'<span style="color:{VIOLATION_COLORS[name].name()}">&#9632; {name}</span>'
            for name in PARAMETER_NAMES
        ]
        return "out of tolerance: " + "&nbsp;&nbsp;".join(swatches)

    def set_violations(self, offsets_ms: dict[str, np.ndarray]) -> None:
        """Supply the moments at which each parameter was out of tolerance.

        Args:
            offsets_ms: Per parameter name, the timestamps of the violating samples measured
                from the first video frame — that is, ``t_ms - meta.video_start_ts_ms``.
                Names outside :data:`~weldtrainer.domain.scoring.PARAMETER_NAMES` are ignored,
                and a missing name simply draws an empty row.
        """
        self._offsets_ms = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in offsets_ms.items()
            if name in VIOLATION_COLORS
        }
        self.update()

    def set_duration_ms(self, duration_ms: int) -> None:
        """Tell the strip how long the video is, which is its horizontal scale.

        Args:
            duration_ms: Duration reported by the player. Until it is positive the strip
                draws its empty rows and nothing else: without a duration there is no
                position to put a violation at, and guessing one from the metrics would put
                the marks somewhere other than where the slider will go.
        """
        self._duration_ms = max(0, int(duration_ms))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the rows, recomputed from the current width.

        Nothing is cached against the widget size, which is what makes the strip survive a
        resize: the columns are derived from ``self.width()`` every time it is painted.

        Args:
            event: The paint event; the whole strip is repainted regardless of its region.
        """
        painter = QPainter(self)
        width = self.width()
        if width <= 0:
            return

        top = 0
        for name in PARAMETER_NAMES:
            row = QRectF(0.0, float(top), float(width), float(TIMELINE_ROW_HEIGHT_PX))
            painter.fillRect(row, TIMELINE_TRACK_COLOR)
            filled = violation_columns(
                self._offsets_ms.get(name), self._duration_ms, width
            )
            if filled is not None:
                colour = VIOLATION_COLORS[name]
                for start, stop in _runs_of_true(filled):
                    painter.fillRect(
                        QRectF(
                            float(start),
                            float(top),
                            float(stop - start + 1),
                            float(TIMELINE_ROW_HEIGHT_PX),
                        ),
                        colour,
                    )
            top += TIMELINE_ROW_HEIGHT_PX + TIMELINE_ROW_GAP_PX


def violation_columns(
    offsets_ms: np.ndarray | None, duration_ms: int, width: int
) -> np.ndarray | None:
    """Reduce a parameter's violations to the pixel columns of the strip they occupy.

    The whole of :class:`TimelineBar`'s arithmetic, kept out of the paint event so that it can
    be checked without a widget — including at a width of zero, which Qt never sends a paint
    event for and which therefore cannot be reached through the widget at all.

    Args:
        offsets_ms: Timestamps of the violating samples measured from the first video frame,
            or ``None`` when the parameter has none.
        duration_ms: Length of the video, which is the strip's horizontal scale.
        width: Current width of the strip, in pixels.

    Returns:
        ``(width,)`` boolean mask, ``True`` in a column where at least one violating sample
        falls; ``None`` when there is nothing to draw — no violations, no duration to place
        them along, or no width to place them in.
    """
    if offsets_ms is None or offsets_ms.size == 0 or duration_ms <= 0 or width <= 0:
        return None
    # Clamped rather than dropped: the metrics stream can outrun the video by a sample, and a
    # column index off either end would be an out-of-bounds write instead of a mark.
    columns = np.clip((offsets_ms / duration_ms * width).astype(np.int64), 0, width - 1)
    filled = np.zeros(width, dtype=np.bool_)
    filled[columns] = True
    return filled


def _polygon(points_px: np.ndarray | None) -> QPolygonF | None:
    """Turn an ``(N, 2)`` array of points into a Qt polygon.

    Args:
        points_px: The points, or ``None``.

    Returns:
        The polygon, or ``None`` for missing or empty input.
    """
    if points_px is None or points_px.shape[0] == 0:
        return None
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points_px])


def _runs_of_true(flags: np.ndarray) -> list[tuple[int, int]]:
    """Split a boolean array into maximal runs of ``True``.

    Adjacent filled columns are drawn as one rectangle rather than a thousand, which matters
    on a strip where a long stretch out of tolerance is the normal case.

    Args:
        flags: One-dimensional boolean array.

    Returns:
        ``(first, last)`` index pairs, both inclusive, in order.
    """
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(start), int(stop) - 1) for start, stop in zip(edges[::2], edges[1::2])]
