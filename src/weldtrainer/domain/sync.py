"""Lining a video frame up with the metrics stream (``FORMAT.md`` §6).

The player asks one question on every frame — *which sample of the stream is this frame
showing?* — and the answer lives here rather than inside the widget, for two reasons. It is
arithmetic on timestamps and has nothing to do with Qt, and it is exactly the part of the
player that has to be tested where no display exists.

Both clocks are absolute unix milliseconds and, in format v0.1, are one scale: the time of
frame ``i`` is ``video_start_ts_ms + round(i * 1000 / video_fps)``. There is no drift model
and no offset to fit.

Nothing here interpolates. A frame is matched to the *nearest recorded sample*, because the
sample carries several quantities at once (position, angle, distance, validity) and blending
two of them would invent a state the sensors never reported. At the nominal 100 Hz the nearest
sample is at most 5 ms away, a sixth of the interval between two frames at 30 fps.
"""

from __future__ import annotations

from typing import Final

import numpy as np

_MS_PER_S: Final[float] = 1000.0


def frame_time_ms(frame_index: int, *, video_start_ts_ms: int, video_fps: float) -> int:
    """Return the absolute timestamp of one video frame (``FORMAT.md`` §6).

    The formula is the spec's, transcribed: ``video_start_ts_ms + round(i * 1000 / fps)``.
    Rounding rather than truncation, so the error stays within half a frame period instead of
    accumulating a whole one towards the end of a recording — at 30 fps truncation is already
    16 ms adrift by frame 2. Python's ``round`` breaks an exact half towards the even value;
    that only arises for frame rates whose period is a whole number of half-milliseconds
    (16 fps, say) and moves the result by 1 ms, well inside one sample interval.

    The index is not range-checked: this module knows the frame rate, not the length of the
    video.

    Args:
        frame_index: Zero-based index of the frame.
        video_start_ts_ms: Absolute timestamp of the first frame, from ``meta.json``.
        video_fps: Frame rate of the video, from ``meta.json``.

    Returns:
        The absolute timestamp of that frame, in milliseconds.

    Raises:
        ValueError: If ``video_fps`` is not a positive finite number. A zero or missing frame
            rate would otherwise divide by zero and place every frame at infinity.
    """
    if not np.isfinite(video_fps) or video_fps <= 0:
        raise ValueError(f"video_fps must be a positive finite number, got {video_fps!r}")
    return int(video_start_ts_ms) + round(frame_index * _MS_PER_S / video_fps)


def sample_index_at(t_ms: np.ndarray, target_ms: int) -> int:
    """Return the index of the sample nearest a moment in time.

    Found by binary search over the timestamps, not by scanning them: the player calls this on
    every frame, and the kit's streams are ~7700 samples long.

    A target outside the recording yields the first or the last sample rather than an
    extrapolation — the player is showing a frame either way, and it is honest to show the
    last thing that was measured. Ties go to the earlier sample, so the answer never depends
    on the direction the timeline was moving.

    Args:
        t_ms: ``(N,)`` timestamps in ascending order, as :class:`MetricsStream` guarantees.
        target_ms: The moment to match, in the same absolute milliseconds.

    Returns:
        The index of the nearest sample, or ``-1`` for an empty stream.
    """
    times = np.atleast_1d(np.asarray(t_ms))
    count = int(times.shape[0])
    if count == 0:
        return -1

    after = int(np.searchsorted(times, target_ms, side="left"))
    if after == 0:
        return 0
    if after == count:
        return count - 1

    before = after - 1
    if int(target_ms) - int(times[before]) <= int(times[after]) - int(target_ms):
        return before
    return after


def sample_range(t_ms: np.ndarray, start_ms: int, end_ms: int) -> tuple[int, int]:
    """Return the index half-interval of the samples inside a time window.

    The window is closed at both ends in *time* — a sample landing exactly on either bound is
    included — while the returned indices are the usual half-open pair, so the samples are
    ``t_ms[lo:hi]``. This is what the fading trail of the HUD needs: give it the last second
    of stream and it gets a slice, with no scan and no copy.

    Args:
        t_ms: ``(N,)`` timestamps in ascending order.
        start_ms: First moment of the window, in absolute milliseconds.
        end_ms: Last moment of the window, inclusive.

    Returns:
        ``(lo, hi)`` such that every sample in ``t_ms[lo:hi]`` lies inside the window;
        ``lo == hi`` when the window holds no samples.

    Raises:
        ValueError: If the window ends before it starts.
    """
    if end_ms < start_ms:
        raise ValueError(f"the window ends before it starts: [{start_ms}, {end_ms}]")

    times = np.atleast_1d(np.asarray(t_ms))
    if times.shape[0] == 0:
        return 0, 0

    low = int(np.searchsorted(times, start_ms, side="left"))
    high = int(np.searchsorted(times, end_ms, side="right"))
    return low, high
