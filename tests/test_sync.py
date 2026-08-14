"""Frame-to-sample synchronisation, tested without a display.

This is the whole reason the arithmetic sits in the domain instead of in the player: every
case below runs in CI, where no Qt application can be started. The numbers are the spec's
(``FORMAT.md`` §6) and the kit's — 30 fps video, 100 Hz metrics.
"""

from __future__ import annotations

import numpy as np
import pytest

from weldtrainer.domain.sync import frame_time_ms, sample_index_at, sample_range

VIDEO_START_MS = 1_782_288_922_310
FPS_30 = 30.0


def frame(index: int, *, fps: float = FPS_30, start: int = VIDEO_START_MS) -> int:
    """Return the timestamp of one frame of the reference video.

    Args:
        index: Zero-based frame index.
        fps: Frame rate.
        start: Timestamp of the first frame.

    Returns:
        The absolute timestamp of the frame, in milliseconds.
    """
    return frame_time_ms(index, video_start_ts_ms=start, video_fps=fps)


# --- frame_time_ms --------------------------------------------------------------------------


def test_the_first_frame_is_the_start_of_the_video() -> None:
    assert frame(0) == VIDEO_START_MS


@pytest.mark.parametrize(
    ("index", "offset_ms"),
    [(1, 33), (2, 67), (15, 500), (29, 967), (30, 1000), (300, 10_000)],
)
def test_a_frame_of_a_thirty_fps_video_lands_on_the_rounded_millisecond(
    index: int, offset_ms: int
) -> None:
    # Truncation would put frame 2 at 66 ms and frame 29 at 966 ms, and the error would grow
    # with the recording instead of staying inside half a frame.
    assert frame(index) == VIDEO_START_MS + offset_ms


def test_one_second_of_a_thirty_fps_video_is_exactly_thirty_frames() -> None:
    assert frame(30) - frame(0) == 1000
    assert frame(60) - frame(30) == 1000


def test_the_frame_time_follows_the_frame_rate_of_the_package() -> None:
    # attempt_02 is a different recording; nothing about the rate is baked in.
    assert frame(25, fps=25.0) == VIDEO_START_MS + 1000
    assert frame(1, fps=25.0) == VIDEO_START_MS + 40
    assert frame(1, fps=60.0) == VIDEO_START_MS + 17


def test_a_fractional_frame_rate_is_carried_through_the_rounding() -> None:
    assert frame(1, fps=29.97) == VIDEO_START_MS + 33
    assert frame(1000, fps=29.97) == VIDEO_START_MS + 33_367


def test_a_negative_index_reads_backwards_from_the_start() -> None:
    assert frame(-30) == VIDEO_START_MS - 1000


@pytest.mark.parametrize("fps", [0.0, -30.0, float("nan"), float("inf")])
def test_a_frame_rate_that_cannot_define_a_period_is_rejected(fps: float) -> None:
    with pytest.raises(ValueError, match="video_fps"):
        frame(1, fps=fps)


# --- sample_index_at ------------------------------------------------------------------------


def hundred_hertz(count: int, *, start: int = VIDEO_START_MS) -> np.ndarray:
    """Return timestamps of a nominal 100 Hz stream.

    Args:
        count: Number of samples.
        start: Timestamp of the first sample.

    Returns:
        ``(count,)`` ``int64`` timestamps, 10 ms apart.
    """
    return start + np.arange(count, dtype=np.int64) * 10


def test_a_target_that_lands_on_a_sample_finds_that_sample() -> None:
    times = hundred_hertz(100)

    assert sample_index_at(times, int(times[0])) == 0
    assert sample_index_at(times, int(times[42])) == 42
    assert sample_index_at(times, int(times[-1])) == 99


@pytest.mark.parametrize(("offset_ms", "expected"), [(1, 40), (4, 40), (6, 41), (9, 41)])
def test_a_target_between_two_samples_finds_the_nearer_one(
    offset_ms: int, expected: int
) -> None:
    times = hundred_hertz(100)

    assert sample_index_at(times, int(times[40]) + offset_ms) == expected


def test_a_target_exactly_between_two_samples_takes_the_earlier_one() -> None:
    # Ties resolve the same way whichever direction the timeline was dragged.
    times = hundred_hertz(100)

    assert sample_index_at(times, int(times[40]) + 5) == 40


def test_a_target_before_the_recording_finds_the_first_sample() -> None:
    times = hundred_hertz(100)

    assert sample_index_at(times, int(times[0]) - 1) == 0
    assert sample_index_at(times, int(times[0]) - 10_000) == 0


def test_a_target_after_the_recording_finds_the_last_sample() -> None:
    times = hundred_hertz(100)

    assert sample_index_at(times, int(times[-1]) + 1) == 99
    assert sample_index_at(times, int(times[-1]) + 10_000) == 99


def test_an_empty_stream_matches_no_sample() -> None:
    assert sample_index_at(np.empty(0, dtype=np.int64), VIDEO_START_MS) == -1


def test_a_stream_of_one_sample_always_matches_it() -> None:
    times = np.array([VIDEO_START_MS], dtype=np.int64)

    assert sample_index_at(times, VIDEO_START_MS - 500) == 0
    assert sample_index_at(times, VIDEO_START_MS) == 0
    assert sample_index_at(times, VIDEO_START_MS + 500) == 0


def test_a_hole_in_the_stream_still_resolves_to_the_nearer_edge() -> None:
    # The 490 ms hole of attempt_02: a frame inside it must fall to whichever side is closer
    # rather than freezing on the sample before it.
    times = np.array([VIDEO_START_MS, VIDEO_START_MS + 490], dtype=np.int64)

    assert sample_index_at(times, VIDEO_START_MS + 100) == 0
    assert sample_index_at(times, VIDEO_START_MS + 244) == 0
    assert sample_index_at(times, VIDEO_START_MS + 246) == 1
    assert sample_index_at(times, VIDEO_START_MS + 400) == 1


def test_matching_a_frame_of_a_kit_shaped_package_uses_the_frame_formula() -> None:
    # 100 Hz metrics against 30 fps video: frame 1 sits 33 ms in, so the nearest sample is
    # the fourth, 30 ms in.
    times = hundred_hertz(1000)

    assert sample_index_at(times, frame(0)) == 0
    assert sample_index_at(times, frame(1)) == 3
    assert sample_index_at(times, frame(30)) == 100


# --- sample_range ---------------------------------------------------------------------------


def test_a_window_returns_the_slice_of_samples_inside_it() -> None:
    times = hundred_hertz(100)

    low, high = sample_range(times, int(times[10]), int(times[20]))

    assert (low, high) == (10, 21)
    assert times[low:high][0] == times[10]
    assert times[low:high][-1] == times[20]


def test_a_window_includes_a_sample_that_lands_exactly_on_either_bound() -> None:
    times = hundred_hertz(100)

    assert sample_range(times, int(times[5]), int(times[5])) == (5, 6)


def test_a_window_between_two_samples_is_empty_rather_than_wrong() -> None:
    times = hundred_hertz(100)

    low, high = sample_range(times, int(times[5]) + 1, int(times[5]) + 9)

    assert low == high
    assert times[low:high].size == 0


def test_a_window_reaching_past_the_recording_is_clamped_to_what_exists() -> None:
    times = hundred_hertz(100)

    assert sample_range(times, int(times[0]) - 5_000, int(times[-1]) + 5_000) == (0, 100)
    assert sample_range(times, int(times[-1]) + 1, int(times[-1]) + 5_000) == (100, 100)
    assert sample_range(times, int(times[0]) - 5_000, int(times[0]) - 1) == (0, 0)


def test_a_window_over_an_empty_stream_is_empty() -> None:
    assert sample_range(np.empty(0, dtype=np.int64), 0, 1_000) == (0, 0)


def test_a_window_that_ends_before_it_starts_is_rejected() -> None:
    with pytest.raises(ValueError, match="ends before it starts"):
        sample_range(hundred_hertz(10), VIDEO_START_MS + 100, VIDEO_START_MS)


def test_a_trailing_window_of_one_second_holds_a_second_of_a_hundred_hertz_stream() -> None:
    # What the fading trail of UI-02 will ask for: everything in the last second.
    times = hundred_hertz(1000)
    now = frame(150)

    low, high = sample_range(times, now - 1000, now)

    assert high - low == 101
    assert int(times[high - 1]) <= now
