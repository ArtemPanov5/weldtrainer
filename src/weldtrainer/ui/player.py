"""Playback window: video, transport controls and a live metric readout (assignment §3.1b).

This is the first half of §3.1b — the frame has to play, pause and seek, and the numbers under
it have to belong to the frame on screen. The overlay itself (seam, corridor, trail, ghost) is
the next task and is deliberately absent here; what this module already puts in place is what
the overlay will be drawn with.

Two decisions are made with that in mind.

**Frames are decoded through a** :class:`~PySide6.QtMultimedia.QVideoSink` **and painted by
hand**, not handed to a ``QVideoWidget``. A ``QVideoWidget`` scales the frame itself and
letterboxes it, leaving the surrounding code to guess where the picture actually landed inside
the widget; the acceptance criteria require the overlay to stay correct across a resize, so the
frame-to-widget transform has to be a value this code owns. :meth:`VideoCanvas.frame_to_widget`
is that value, it is used to paint the frame, and the overlay will use the same one.

**The current sample is recomputed from the player's position on every frame**, never
accumulated. The transform from a position to a sample index lives in
:mod:`weldtrainer.domain.sync`, is pure, and is tested without a display. Because nothing is
counted forwards, a seek in either direction cannot desynchronise the readout: there is no
counter to repair.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, Qt, QUrl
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
    QHBoxLayout,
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
from weldtrainer.domain.sync import sample_index_at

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


@dataclass(frozen=True, slots=True)
class PassAnalysis:
    """Everything about a pass that needs the exercise: the seam and the pass on it.

    Built once when the window opens, because projecting a stream of ~7700 samples onto the
    seam is not something to do per frame. The calibration is kept even though nothing here
    draws yet: converting the seam from millimetres to pixels is what the overlay will need.

    Attributes:
        calibration: The package's pixel/millimetre mapping.
        seam: The exercise seam.
        grid: The 1 mm grid over that seam.
        projection: Every sample of the pass projected onto the seam.
        gridded: The pass reduced onto the grid; the source of the per-cell speed.
    """

    calibration: Calibration
    seam: Seam
    grid: SeamGrid
    projection: Projection
    gridded: GriddedPass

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
        return cls(
            calibration=calibration,
            seam=seam,
            grid=grid,
            projection=projection,
            gridded=grid_pass(projection, package.stream, grid),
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
    """A widget that paints one video frame, centred and in proportion.

    The frame is drawn through :meth:`frame_to_widget` rather than stretched to fill, so the
    picture keeps its aspect ratio at any window size and so that the mapping from frame
    pixels to widget pixels exists as a value other code can use.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create an empty canvas.

        Args:
            parent: Parent widget, if any.
        """
        super().__init__(parent)
        self._frame: QImage | None = None
        self.setMinimumSize(320, 180)

    @property
    def frame(self) -> QImage | None:
        """The frame currently displayed, or ``None`` before the first one arrives."""
        return self._frame

    def set_frame(self, image: QImage) -> None:
        """Show a new frame.

        Args:
            image: The decoded frame. A null image clears the canvas.
        """
        self._frame = None if image.isNull() else image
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
        """Paint the current frame.

        Args:
            event: The paint event; the whole widget is repainted regardless of its region,
                because the letterbox has to be repainted with the frame.
        """
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._frame is None:
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setTransform(self.frame_to_widget())
        painter.drawImage(QPoint(0, 0), self._frame)


class PlayerWindow(QMainWindow):
    """The playback window: canvas, transport controls and the readout under them."""

    def __init__(
        self,
        package: LoadedPackage,
        exercise: Exercise | None = None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        """Open a window on one recording package.

        Args:
            package: The loaded package to play.
            exercise: The exercise, if one was supplied. Without it the window still plays the
                video and still shows what the package alone knows — time, frame, angle,
                distance, validity — but not the seam-relative values, which do not exist
                until a seam does.
            parent: Parent widget, if any.
        """
        super().__init__(parent)
        self._package = package
        self._analysis = None if exercise is None else PassAnalysis.build(package, exercise)
        self._dragging = False
        self._priming = False

        meta = package.meta
        self.setWindowTitle(
            f"{meta.attempt_id} — {meta.student_name} ({meta.package_type})"
        )
        self._canvas = VideoCanvas(self)
        self._play_button = QPushButton("▶ Play", self)
        self._timeline = QSlider(Qt.Orientation.Horizontal, self)
        self._readout: dict[str, QLabel] = {}
        self._build_layout()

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

    # --- construction -----------------------------------------------------------------

    def _build_layout(self) -> None:
        """Assemble the canvas, the transport row and the readout grid."""
        self._play_button.clicked.connect(self._toggle_playback)
        # Without this the button keeps the keyboard focus and swallows the space bar, which
        # would then toggle playback twice.
        self._play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._timeline.setRange(0, 0)
        self._timeline.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._timeline.sliderPressed.connect(self._on_slider_pressed)
        self._timeline.sliderMoved.connect(self._on_slider_moved)
        self._timeline.sliderReleased.connect(self._on_slider_released)

        transport = QHBoxLayout()
        transport.addWidget(self._play_button)
        transport.addWidget(self._timeline, stretch=1)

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
            A one-line summary of the package, the exercise and the loader's findings.
        """
        stream = self._package.stream
        issues = len(self._package.report.issues)
        parts = [
            f"{len(stream)} samples",
            "no exercise — seam values unavailable"
            if self._analysis is None
            else f"seam {self._analysis.seam.length_mm:.1f} mm, {len(self._analysis.grid)} cells",
            f"{issues} loader issue(s)" if issues else "no loader issues",
        ]
        return "  |  ".join(parts)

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

        Args:
            duration_ms: Duration reported by the player, in milliseconds.
        """
        self._timeline.setRange(0, max(0, duration_ms))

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
        """Recompute every displayed value from the player's current position.

        Recomputed, never advanced: this is what makes a seek in either direction correct by
        construction. The position is turned into an absolute timestamp with the package's
        ``video_start_ts_ms`` and matched against the stream by
        :func:`~weldtrainer.domain.sync.sample_index_at`.
        """
        meta = self._package.meta
        stream = self._package.stream
        position_ms = int(self._player.position())
        absolute_ms = meta.video_start_ts_ms + position_ms
        index = sample_index_at(stream.t_ms, absolute_ms)

        self._readout["time"].setText(
            f"{_clock(position_ms)}  (abs {absolute_ms})"
        )
        self._readout["frame"].setText(str(round(position_ms * meta.video_fps / _MS_PER_S)))

        if index < 0:
            for key in ("sample", "s", "d", "angle", "dist", "speed", "valid"):
                self._readout[key].setText(_MISSING)
            return

        offset_ms = int(stream.t_ms[index]) - absolute_ms
        self._readout["sample"].setText(f"#{index}  ({offset_ms:+d} ms)")
        self._readout["angle"].setText(_number(float(stream.angle_deg[index])))
        self._readout["dist"].setText(_number(float(stream.dist_mm[index])))
        self._readout["valid"].setText("yes" if bool(stream.valid[index]) else "no")

        analysis = self._analysis
        if analysis is None:
            for key in ("s", "d", "speed"):
                self._readout[key].setText(_MISSING)
            return

        s_mm = float(analysis.projection.s_mm[index])
        self._readout["s"].setText(_number(s_mm))
        self._readout["d"].setText(_number(float(analysis.projection.d_mm[index])))
        self._readout["speed"].setText(_number(analysis.speed_at(s_mm)))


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


def run_player(package: LoadedPackage, exercise: Exercise | None = None) -> int:
    """Open the player on a package and run until the window is closed.

    Args:
        package: The loaded recording package.
        exercise: The exercise, if one was supplied.

    Returns:
        The Qt application's exit code.
    """
    application = QApplication.instance()
    if application is None:
        application = QApplication(sys.argv[:1])

    window = PlayerWindow(package, exercise)
    window.resize(1024, 720)
    window.show()
    return int(application.exec())
