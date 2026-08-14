"""Qt user interface of the analysis station.

Everything that needs PySide6 lives under this package, and nothing under
:mod:`weldtrainer.domain` imports it — the domain is what CI runs, and CI has no display. The
dependency points one way only: the player reads the domain, the domain knows nothing about
the player.

Importing this package imports PySide6. The command line imports it lazily, inside the ``play``
subcommand, so ``inspect`` keeps working on a machine that has no Qt installed.
"""

from __future__ import annotations

from weldtrainer.ui.overlay import (
    OverlayPainter,
    OverlayScene,
    TimelineBar,
    ghost_in_frame_px,
    seam_in_frame_px,
    track_in_frame_px,
)
from weldtrainer.ui.player import PassAnalysis, PlayerWindow, VideoCanvas, run_player

__all__ = [
    "OverlayPainter",
    "OverlayScene",
    "PassAnalysis",
    "PlayerWindow",
    "TimelineBar",
    "VideoCanvas",
    "ghost_in_frame_px",
    "run_player",
    "seam_in_frame_px",
    "track_in_frame_px",
]
