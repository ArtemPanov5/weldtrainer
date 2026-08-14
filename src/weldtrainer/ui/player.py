"""Playback window: video, transport controls, the overlay and a live metric readout (§3.1b).

The window owns the transport (play, pause, seek), the numbers under the frame and the strip
of violations above the slider; *what* the markup looks like lives next door in
:mod:`weldtrainer.ui.overlay`, which knows how to draw a scene but nothing about media players.

Three decisions shape this module.

**Frames are decoded through a** :class:`~PySide6.QtMultimedia.QVideoSink` **and painted by
hand**, not handed to a ``QVideoWidget``. A ``QVideoWidget`` scales the frame itself and
letterboxes it, leaving the surrounding code to guess where the picture actually landed inside
the widget; the acceptance criteria require the overlay to stay correct across a resize, so the
frame-to-widget transform has to be a value this code owns. :meth:`VideoCanvas.frame_to_widget`
is that value, the frame is painted with it, and the overlay is placed with the same one — so
the two cannot come apart at any window size.

**The current sample is recomputed from the player's position on every frame**, never
accumulated. The transform from a position to a sample index lives in
:mod:`weldtrainer.domain.sync`, is pure, and is tested without a display. Because nothing is
counted forwards, a seek in either direction cannot desynchronise either the readout or the
overlay: there is no counter to repair.

**Everything that costs millimetres-to-pixels is computed once**, when the package is opened,
and kept in :class:`PassAnalysis`. Per frame there is one ``QTransform`` and a slice.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, QUrl
from PySide6.QtGui import (
    QFontDatabase,
    QImage,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QShortcut,
    QTransform,
)
from PySide6.QtMultimedia import QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from weldtrainer.domain.geometry import Calibration, Projection, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, grid_pass
from weldtrainer.domain.models import Exercise, LoadedPackage
from weldtrainer.domain.scoring import parameter_bounds, per_sample_violations
from weldtrainer.domain.sync import sample_index_at, sample_range
from weldtrainer.ui.overlay import (
    TRAIL_DURATION_MS,
    OverlayPainter,
    OverlayScene,
    TimelineBar,
    ghost_in_frame_px,
    seam_in_frame_px,
    tolerance_mark,
    track_in_frame_px,
)

_MS_PER_S: float = 1000.0
_MISSING: str = "—"
"""What an unmeasured value looks like in the readout. Not ``nan``: the operator is being told
that nothing was recorded, which is a fact about the stand and not a floating-point state."""

_READOUT_FIELDS: tuple[tuple[str, str], ...] = (
    ("time", "time"),
    ("frame", "frame"),
    ("sample", "sample"),
    ("s", "s, mm"),
    ("d", "d, mm"),
    ("angle", "angle, °"),
    ("dist", "distance, mm"),
    ("speed", "speed, mm/s"),
    ("valid", "valid"),
)
_READOUT_COLUMNS: int = 3

_SCORED_READOUT_FIELDS: dict[str, str] = {
    "d": "trajectory",
    "angle": "angle",
    "dist": "distance",
    "speed": "speed",
}
"""Which readout fields carry a tolerance, and which parameter states it.

The bounds themselves are never written down here — they are fetched through
:func:`~weldtrainer.domain.scoring.parameter_bounds` on every refresh, so the colour under the
frame and the score in the report are decided by one piece of code reading one file.
"""


@dataclass(frozen=True, slots=True)
class PassAnalysis:
    """Everything about a pass that needs the exercise: the seam, the pass on it, its verdicts.

    Built once when the window opens. Projecting ~7700 samples onto the seam, gridding them
    and converting the seam into pixels are all things that do not depend on the size of the
    window, so none of them belongs in a paint event: what is left per frame is one
    ``QTransform`` and an index.

    Attributes:
        exercise: The parsed ``exercise.json``; kept so that tolerances can be read from it at
            the moment they are needed rather than copied out of it.
        calibration: The package's pixel/millimetre mapping.
        seam: The exercise seam.
        grid: The 1 mm grid over that seam.
        projection: Every sample of the pass projected onto the seam.
        gridded: The pass reduced onto the grid; the source of the per-cell speed.
        seam_px: ``(M, 2)`` seam vertices in this package's frame pixels.
        corridor_halfwidth_px: The tolerance half-width in this package's frame pixels.
        violations: Per parameter, a boolean array over the stream — ``True`` where the value
            was known and out of tolerance. Feeds both the strip of violations and, through
            the same bounds, the colour of the readout.
    """

    exercise: Exercise
    calibration: Calibration
    seam: Seam
    grid: SeamGrid
    projection: Projection
    gridded: GriddedPass
    seam_px: np.ndarray
    corridor_halfwidth_px: float
    violations: dict[str, np.ndarray]

    @classmethod
    def build(cls, package: LoadedPackage, exercise: Exercise) -> PassAnalysis:
        """Project and grid a loaded package against an exercise.

        Args:
            package: The loaded recording package.
            exercise: The parsed ``exercise.json``.

        Returns:
            The analysis of that pass.
        """
        calibration = Calibration.from_meta(package.meta)
        seam = Seam.from_polyline(exercise.seam_polyline_mm)
        grid = SeamGrid.over(seam)
        x_mm, y_mm = calibration.to_mm(package.stream.x_px, package.stream.y_px)
        projection = project_to_seam(x_mm, y_mm, seam)
        gridded = grid_pass(projection, package.stream, grid)
        return cls(
            exercise=exercise,
            calibration=calibration,
            seam=seam,
            grid=grid,
            projection=projection,
            gridded=gridded,
            seam_px=seam_in_frame_px(seam, calibration),
            corridor_halfwidth_px=exercise.corridor_halfwidth_mm * calibration.px_per_mm,
            violations=per_sample_violations(projection, package.stream, gridded, exercise),
        )

    def speed_at(self, s_mm: float) -> float:
        """Return the speed of the cell a distance along the seam falls in.

        Args:
            s_mm: Distance along the seam, in millimetres.

        Returns:
            The cell's speed in mm/s, or ``NaN`` if the distance is unknown or the cell has
            no measured speed.
        """
        if not np.isfinite(s_mm):
            return float("nan")
        cell = int(self.grid.cell_of(np.array([s_mm], dtype=np.float64))[0])
        return float(self.gridded.speed_mm_s[cell]) if cell >= 0 else float("nan")


class VideoCanvas(QWidget):
    """A widget that paints one video frame, centred and in proportion, with the overlay on it.

    The frame is drawn through :meth:`frame_to_widget` rather than stretched to fill, so the
    picture keeps its aspect ratio at any window size and so that the mapping from frame
    pixels to widget pixels exists as a value the overlay can be placed with. The canvas
    itself draws nothing but the frame: the markup is an :class:`~weldtrainer.ui.overlay.
    OverlayPainter` handed to it, and the canvas only tells it which sample is current.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty canvas.

        Args:
            parent: Parent widget, if any.
        """
        super().__init__(parent)
        self._frame: QImage | None = None
        self._overlay: OverlayPainter | None = None
        self._current_index: int = -1
        self._trail: tuple[int, int] = (0, 0)
        self.setMinimumSize(320, 180)

    @property
    def frame(self) -> QImage | None:
        """The frame currently displayed, or ``None`` before the first one arrives."""
        return self._frame

    @property
    def overlay(self) -> OverlayPainter | None:
        """The markup drawn over the frame, or ``None`` when there is nothing to draw."""
        return self._overlay

    def set_frame(self, image: QImage) -> None:
        """Show a new frame.

        Args:
            image: The decoded frame. A null image clears the canvas.
        """
        self._frame = None if image.isNull() else image
        self.update()

    def set_overlay(self, scene: OverlayScene | None) -> None:
        """Install the markup to draw over the frame, or remove it.

        Args:
            scene: The frame-pixel geometry of the overlay, or ``None`` for a bare picture.
        """
        self._overlay = None if scene is None else OverlayPainter(scene)
        self.update()

    def set_overlay_state(self, *, current_index: int, trail: tuple[int, int]) -> None:
        """Move the overlay to a moment in the pass.

        Args:
            current_index: Index of the sample nearest the displayed frame, or ``-1``.
            trail: The ``(lo, hi)`` half-open slice of samples behind that moment.
        """
        if (current_index, trail) == (self._current_index, self._trail):
            return
        self._current_index = current_index
        self._trail = trail
        self.update()

    def frame_to_widget(self) -> QTransform:
        """Return the mapping from frame pixels to widget pixels.

        A uniform scale — the smaller of the two ratios, so the whole frame fits — followed by
        the translation that centres what is left over. The same transform paints the frame
        and will place the overlay on it, which is what keeps the two together when the window
        is resized.

        Returns:
            The transform; the identity while there is no frame to map.
        """
        transform = QTransform()
        frame = self._frame
        if frame is None or frame.width() <= 0 or frame.height() <= 0:
            return transform

        scale = min(self.width() / frame.width(), self.height() / frame.height())
        transform.translate(
            (self.width() - frame.width() * scale) / 2.0,
            (self.height() - frame.height() * scale) / 2.0,
        )
        transform.scale(scale, scale)
        return transform

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the current frame and the markup over it.

        The frame is drawn *through* the transform; the overlay is drawn **after** the
        transform has been dropped, and only uses it to map points. That is the whole reason
        the markup keeps its line widths, its marker and its opacity at any window size — see
        the module docstring of :mod:`weldtrainer.ui.overlay`.

        Args:
            event: The paint event; the whole widget is repainted regardless of its region,
                because the letterbox has to be repainted with the frame.
        """
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._frame is None:
            return

        transform = self.frame_to_widget()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setTransform(transform)
        painter.drawImage(QPoint(0, 0), self._frame)
        painter.resetTransform()

        if self._overlay is None:
            return
        # The markup belongs to the picture, so it is kept inside it: a Ghost from a package
        # that does not match this one would otherwise sprawl across the letterbox instead of
        # being visibly off the seam.
        painter.setClipRect(transform.mapRect(QRectF(self._frame.rect())))
        self._overlay.paint(
            painter, transform, current_index=self._current_index, trail=self._trail
        )


class PlayerWindow(QMainWindow):
    """The playback window: the canvas, the transport block and the readout under them.

    Top to bottom: the frame with its markup, the strip of violations, the play button and the
    slider, the strip's legend, and the numbers. The strip and the slider share a column of the
    transport grid so that they also share a horizontal axis — a mark on the strip sits above
    the slider position that shows the frame it belongs to.
    """

    def __init__(
        self,
        package: LoadedPackage,
        exercise: Exercise | None = None,
        *,
        ghost: LoadedPackage | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Open a window on one recording package.

        Args:
            package: The loaded package to play.
            exercise: The exercise, if one was supplied. Without it the window still plays the
                video and still shows what the package alone knows — time, frame, angle,
                distance, validity, and the electrode with its trail, all of which are in the
                package — but not the seam, the corridor, the tolerance colours or the strip
                of violations, none of which exist until an exercise does.
            ghost: The instructor's package, if one was supplied. Its trajectory is
                re-projected into this package's frame; it needs no exercise, only the two
                calibrations.
            parent: Parent widget, if any.
        """
        super().__init__(parent)
        self._package = package
        self._ghost = ghost
        self._analysis = None if exercise is None else PassAnalysis.build(package, exercise)
        self._dragging = False
        self._priming = False
        self._readout_color: dict[str, str] = {}

        meta = package.meta
        self.setWindowTitle(
            f"{meta.attempt_id} — {meta.student_name} ({meta.package_type})"
        )
        self._canvas = VideoCanvas(self)
        self._play_button = QPushButton("▶ Play", self)
        self._timeline = QSlider(Qt.Orientation.Horizontal, self)
        self._violations = TimelineBar(self)
        self._readout: dict[str, QLabel] = {}
        self._build_layout()
        self._build_overlay()

        self._sink = QVideoSink(self)
        self._player = QMediaPlayer(self)
        self._player.setVideoSink(self._sink)
        self._connect_signals()
        self._player.setSource(QUrl.fromLocalFile(str(self.video_path)))
        self._refresh_readout()

        # Qt decodes nothing until playback starts — not even after a seek to 0 — so a window
        # that opens paused opens black. Playing until the first frame arrives and pausing on
        # it costs one frame and gives the operator something to look at, with a readout that
        # already means something.
        self._priming = True
        self._player.play()

    @property
    def video_path(self) -> Path:
        """Path of the video file inside the package."""
        return self._package.path / self._package.meta.video_file

    @property
    def analysis(self) -> PassAnalysis | None:
        """The seam-relative analysis, or ``None`` when no exercise was supplied."""
        return self._analysis

    @property
    def canvas(self) -> VideoCanvas:
        """The widget the frame and the overlay are painted on."""
        return self._canvas

    @property
    def violations(self) -> TimelineBar:
        """The strip of out-of-tolerance stretches above the slider."""
        return self._violations

    # --- construction -----------------------------------------------------------------

    def _build_layout(self) -> None:
        """Assemble the canvas, the transport block and the readout grid."""
        self._play_button.clicked.connect(self._toggle_playback)
        # Without this the button keeps the keyboard focus and swallows the space bar, which
        # would then toggle playback twice.
        self._play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._timeline.setRange(0, 0)
        self._timeline.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._timeline.sliderPressed.connect(self._on_slider_pressed)
        self._timeline.sliderMoved.connect(self._on_slider_moved)
        self._timeline.sliderReleased.connect(self._on_slider_released)

        # A grid rather than a row, so that the strip of violations sits in the slider's own
        # column: the two share a time axis, and a strip offset by the width of a button
        # would put every mark somewhere other than where the slider says it is.
        legend = QLabel(TimelineBar.legend_html(), self)
        legend.setTextFormat(Qt.TextFormat.RichText)
        transport = QGridLayout()
        transport.addWidget(self._violations, 0, 1)
        transport.addWidget(self._play_button, 1, 0)
        transport.addWidget(self._timeline, 1, 1)
        transport.addWidget(legend, 2, 1)
        transport.setColumnStretch(1, 1)
        if self._analysis is None:
            self._violations.hide()
            legend.hide()

        readout = QGridLayout()
        # The system's own fixed-width font, asked for by role rather than by name: the
        # numbers change several times a second and must not make the row jump, and the
        # application has to come up on a clean Windows machine as well as on this one.
        monospace = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        for position, (key, caption) in enumerate(_READOUT_FIELDS):
            row, column = divmod(position, _READOUT_COLUMNS)
            name = QLabel(f"{caption}:", self)
            value = QLabel(_MISSING, self)
            value.setFont(monospace)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            readout.addWidget(name, row, column * 2)
            readout.addWidget(value, row, column * 2 + 1)
            readout.setColumnStretch(column * 2 + 1, 1)
            self._readout[key] = value

        layout = QVBoxLayout()
        layout.addWidget(self._canvas, stretch=1)
        layout.addLayout(transport)
        layout.addLayout(readout)

        central = QWidget(self)
        central.setLayout(layout)
        self.setCentralWidget(central)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_playback)
        self.statusBar().showMessage(self._loaded_message())

    def _build_overlay(self) -> None:
        """Compute the markup once and hand it to the canvas.

        Every conversion here is millimetres-to-frame-pixels or one calibration to another,
        and none of it depends on the size of the window — which is exactly why it happens on
        open and not in a paint event.

        The scene is built from whatever is available. The seam and its corridor need the
        exercise; the electrode and its trail are in the package itself; the Ghost needs only
        the two calibrations. Each is drawn when it can be, and left out when it cannot.
        """
        analysis = self._analysis
        self._canvas.set_overlay(
            OverlayScene(
                seam_px=None if analysis is None else analysis.seam_px,
                corridor_halfwidth_px=0.0 if analysis is None else analysis.corridor_halfwidth_px,
                track_px=track_in_frame_px(self._package.stream),
                ghost_px=None
                if self._ghost is None
                else ghost_in_frame_px(self._ghost, Calibration.from_meta(self._package.meta)),
            )
        )
        if analysis is None:
            return

        start_ms = self._package.meta.video_start_ts_ms
        t_ms = self._package.stream.t_ms
        self._violations.set_violations(
            {
                name: (t_ms[mask] - start_ms).astype(np.float64)
                for name, mask in analysis.violations.items()
            }
        )

    def _connect_signals(self) -> None:
        """Wire the media player to the canvas, the timeline and the readout."""
        self._sink.videoFrameChanged.connect(self._on_frame)
        self._player.positionChanged.connect(self._on_position_changed)
        self._player.durationChanged.connect(self._on_duration_changed)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._player.errorOccurred.connect(self._on_error)

    def _loaded_message(self) -> str:
        """Return the status-bar line describing what was loaded.

        Returns:
            A one-line summary of the package, the exercise, the Ghost and the loader's
            findings.
        """
        stream = self._package.stream
        issues = len(self._package.report.issues)
        parts = [
            f"{len(stream)} samples",
            "no exercise — seam values unavailable"
            if self._analysis is None
            else f"seam {self._analysis.seam.length_mm:.1f} mm, {len(self._analysis.grid)} cells",
            self._ghost_message(),
            f"{issues} loader issue(s)" if issues else "no loader issues",
        ]
        return "  |  ".join(part for part in parts if part)

    def _ghost_message(self) -> str:
        """Return the status-bar fragment describing the reference package.

        A Ghost recorded for a different exercise is not a reason to fail — the geometry still
        converts, and the operator may well have loaded it on purpose — but it is a reason to
        say so out loud. Comparing a pass against a reference for another exercise means
        nothing, and the one thing worse than not knowing it is not being told.

        Returns:
            The fragment, or an empty string when no Ghost was supplied.
        """
        ghost = self._ghost
        if ghost is None:
            return ""
        summary = f"ghost {ghost.meta.attempt_id} ({len(ghost.stream)} samples)"
        if ghost.meta.exercise_id != self._package.meta.exercise_id:
            return (
                f"{summary} — WARNING: it was recorded for exercise "
                f"{ghost.meta.exercise_id!r}, this pass for {self._package.meta.exercise_id!r}"
            )
        return summary

    # --- transport --------------------------------------------------------------------

    def _toggle_playback(self) -> None:
        """Start playback, or pause it if it is already running."""
        if self._priming:
            # Space pressed in the moment between opening the window and the first frame
            # arriving. The player is already running to fetch that frame, so the operator
            # gets what they asked for by simply cancelling the pause that was going to
            # follow it.
            self._priming = False
            return
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
            return
        duration = self._player.duration()
        if duration > 0 and self._player.position() >= duration:
            self._player.setPosition(0)
        self._player.play()

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        """Keep the button caption in step with the player.

        Args:
            state: The new playback state.
        """
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._play_button.setText("⏸ Pause" if playing else "▶ Play")

    def _on_slider_pressed(self) -> None:
        """Take the timeline out of the player's hands while it is being dragged."""
        self._dragging = True

    def _on_slider_moved(self, value: int) -> None:
        """Seek while the timeline is being dragged.

        Args:
            value: The position under the cursor, in milliseconds.
        """
        self._player.setPosition(value)

    def _on_slider_released(self) -> None:
        """Seek to where the timeline was let go and hand it back to the player."""
        self._dragging = False
        self._player.setPosition(self._timeline.value())

    def _on_duration_changed(self, duration_ms: int) -> None:
        """Resize the timeline to the length of the video.

        The strip of violations is given the same duration, so that a mark on it sits above
        the slider position that shows the frame it belongs to.

        Args:
            duration_ms: Duration reported by the player, in milliseconds.
        """
        self._timeline.setRange(0, max(0, duration_ms))
        self._violations.set_duration_ms(duration_ms)

    def _on_position_changed(self, position_ms: int) -> None:
        """Follow the player along the timeline.

        Args:
            position_ms: The new position, in milliseconds from the start of the video.
        """
        if not self._dragging:
            self._timeline.setValue(position_ms)
        self._refresh_readout()

    def _on_error(self, error: QMediaPlayer.Error, message: str) -> None:
        """Report a playback failure instead of dying quietly.

        Args:
            error: The error code reported by the player.
            message: The description that came with it.
        """
        if error == QMediaPlayer.Error.NoError:
            return
        self.statusBar().showMessage(f"Playback error: {message or error.name}")

    # --- the frame and its numbers ----------------------------------------------------

    def _on_frame(self, frame: QVideoFrame) -> None:
        """Show a decoded frame and refresh the numbers under it.

        Args:
            frame: The frame handed over by the video sink.
        """
        image = frame.toImage()
        if image.isNull():
            return
        # Copied off the sink's buffer, which is unmapped as soon as this returns.
        self._canvas.set_frame(image.copy())
        if self._priming:
            self._priming = False
            self._player.pause()
            self._player.setPosition(0)
        self._refresh_readout()

    def _refresh_readout(self) -> None:
        """Recompute every displayed value, and the overlay's moment, from the position.

        Recomputed, never advanced: this is what makes a seek in either direction correct by
        construction, for the markup as much as for the numbers. The position is turned into
        an absolute timestamp with the package's ``video_start_ts_ms`` and matched against the
        stream by :func:`~weldtrainer.domain.sync.sample_index_at`; the trail is the window of
        :data:`~weldtrainer.ui.overlay.TRAIL_DURATION_MS` ending at that same moment, cut by
        :func:`~weldtrainer.domain.sync.sample_range`. Neither carries anything over from the
        previous frame.
        """
        meta = self._package.meta
        stream = self._package.stream
        position_ms = int(self._player.position())
        absolute_ms = meta.video_start_ts_ms + position_ms
        index = sample_index_at(stream.t_ms, absolute_ms)
        self._canvas.set_overlay_state(
            current_index=index,
            trail=sample_range(stream.t_ms, absolute_ms - TRAIL_DURATION_MS, absolute_ms),
        )

        self._readout["time"].setText(
            f"{_clock(position_ms)}  (abs {absolute_ms})"
        )
        self._readout["frame"].setText(str(round(position_ms * meta.video_fps / _MS_PER_S)))

        if index < 0:
            for key in ("sample", "s", "d", "angle", "dist", "speed", "valid"):
                self._set_value(key, math.nan)
            return

        offset_ms = int(stream.t_ms[index]) - absolute_ms
        self._readout["sample"].setText(f"#{index}  ({offset_ms:+d} ms)")
        self._set_value("angle", float(stream.angle_deg[index]))
        self._set_value("dist", float(stream.dist_mm[index]))
        self._readout["valid"].setText("yes" if bool(stream.valid[index]) else "no")

        analysis = self._analysis
        if analysis is None:
            for key in ("s", "d", "speed"):
                self._set_value(key, math.nan)
            return

        s_mm = float(analysis.projection.s_mm[index])
        self._set_value("s", s_mm)
        self._set_value("d", float(analysis.projection.d_mm[index]))
        self._set_value("speed", analysis.speed_at(s_mm))

    def _set_value(self, key: str, value: float) -> None:
        """Write one measured value into the readout, marked against its tolerance.

        A value the exercise puts a band on is shown with a tick or a cross and coloured; the
        mark is not decoration but the accessible half of the indication, since colour alone
        survives neither a projector nor colour-blindness. An unmeasured value gets neither: a
        ``NaN`` says the sensor was down, not that the welder was wrong.

        The bounds come from :func:`~weldtrainer.domain.scoring.parameter_bounds`, read afresh
        on every refresh, so nothing here can disagree with the score.

        Args:
            key: Which readout field to write.
            value: The value, possibly ``NaN``.
        """
        label = self._readout[key]
        parameter = _SCORED_READOUT_FIELDS.get(key)
        analysis = self._analysis
        if parameter is None or analysis is None:
            label.setText(_number(value))
            self._colour_value(key, None)
            return

        mark = tolerance_mark(value, parameter_bounds(analysis.exercise, parameter))
        label.setText(f"{_number(value)} {mark.mark}".rstrip())
        self._colour_value(key, None if mark.color is None else mark.color.name())

    def _colour_value(self, key: str, colour: str | None) -> None:
        """Set the colour of one readout label, and only when it actually changes.

        Args:
            key: Which readout field to colour.
            colour: The colour as ``#rrggbb``, or ``None`` for the theme's own text colour.
        """
        sheet = "" if colour is None else f"color: {colour};"
        if self._readout_color.get(key) == sheet:
            return
        # Restyling a label is not free and the readout is refreshed with every position
        # change, so it is done on a change of verdict rather than thirty times a second.
        self._readout_color[key] = sheet
        self._readout[key].setStyleSheet(sheet)


def _number(value: float, digits: int = 2) -> str:
    """Format one measured value for the readout.

    Args:
        value: The value, possibly ``NaN``.
        digits: Digits after the decimal point.

    Returns:
        The formatted number, or the missing-value mark.
    """
    return _MISSING if not np.isfinite(value) else f"{value:.{digits}f}"


def _clock(position_ms: int) -> str:
    """Format a position in the video as minutes, seconds and milliseconds.

    Args:
        position_ms: Milliseconds from the start of the video.

    Returns:
        The position as ``m:ss.mmm``.
    """
    seconds, milliseconds = divmod(max(0, position_ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}:{seconds:02d}.{milliseconds:03d}"


def run_player(
    package: LoadedPackage,
    exercise: Exercise | None = None,
    *,
    ghost: LoadedPackage | None = None,
) -> int:
    """Open the player on a package and run until the window is closed.

    Args:
        package: The loaded recording package.
        exercise: The exercise, if one was supplied.
        ghost: The instructor's package, if one was supplied.

    Returns:
        The Qt application's exit code.
    """
    application = QApplication.instance()
    if application is None:
        application = QApplication(sys.argv[:1])

    window = PlayerWindow(package, exercise, ghost=ghost)
    window.resize(1024, 720)
    window.show()
    return int(application.exec())
