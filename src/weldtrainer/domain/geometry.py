"""Pure geometry: pixel/millimetre calibration, seam projection and backtrack detection.

This layer answers three questions and nothing else:

* where is a pixel in table millimetres, and back (``FORMAT.md`` §5);
* how far along the seam is the electrode (``s``) and how far off its axis (``d``)
  — the assignment's §3.1c;
* did the welder ever move *backwards* along the seam, and how deep.

It deliberately knows nothing about tolerances. ``corridor_halfwidth_mm``, ``angle_range_deg``,
``dist_range_mm`` and ``speed_range_mm_s`` describe what counts as *good welding*; they are the
scoring layer's input. The only thing geometry takes from ``exercise.json`` is the seam
polyline, and even that arrives through :meth:`Seam.from_polyline` rather than through the
config model, so the maths can be tested without any configuration at all.

Resampling onto an ``s`` grid and the speed derived from it are the next step (§3.1d) and are
not done here: everything below is per-sample.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from weldtrainer.domain.models import PackageMeta

DEFAULT_MIN_BACKTRACK_DEPTH_MM: Final[float] = 2.0
"""How far ``s`` must fall below its running maximum before the dip counts as a backtrack.

Chosen from the supplied kit rather than from taste. Across all three packages the deepest
dip produced by measurement noise is 1.031 mm, while the single genuine backtrack (the welder
returning over the bead in ``attempt_01``) is 12.609 mm deep. Nothing at all lies between
them, so every threshold in 1.04 .. 12.60 mm yields the same answer; 2.0 sits in the lower half
of that corridor, close enough to the noise floor to keep a shallow real return detectable.

The kit does not pin the value down any further — it only shows that the choice is not
delicate. A recording with genuinely shallower returns would need it lowered.
"""


@dataclass(frozen=True, slots=True)
class Calibration:
    """The pixel/millimetre mapping of one package (``FORMAT.md`` §5).

    The table axes are aligned with the image axes — x to the right, y **down** — so the
    mapping is a scale plus an offset, with no rotation and no flip::

        x_px = origin_px[0] + X_mm * px_per_mm
        y_px = origin_px[1] + Y_mm * px_per_mm

    Calibration is a property of a package, not of the system: the table can be reoriented
    between sessions, so two packages of the same exercise may map pixels differently.

    Attributes:
        origin_px: Pixel coordinates of the table origin.
        px_per_mm: Pixels per millimetre of the table; strictly positive.
    """

    origin_px: tuple[float, float]
    px_per_mm: float

    def __post_init__(self) -> None:
        """Reject a scale that cannot define a mapping.

        Raises:
            ValueError: If ``px_per_mm`` is not a positive finite number. Dividing by zero
                would quietly produce ``inf`` millimetres and carry that far down the
                pipeline instead of failing where the bad calibration actually is.
        """
        if not np.isfinite(self.px_per_mm) or self.px_per_mm <= 0:
            raise ValueError(
                f"px_per_mm must be a positive finite number, got {self.px_per_mm!r}"
            )

    @classmethod
    def from_meta(cls, meta: PackageMeta) -> Calibration:
        """Build the calibration of a loaded package.

        Args:
            meta: Parsed ``meta.json`` of the package.

        Returns:
            The calibration described by that metadata.

        Raises:
            ValueError: If the metadata carries a non-positive ``px_per_mm``.
        """
        return cls(origin_px=meta.origin_px, px_per_mm=meta.px_per_mm)

    def to_mm(self, x_px: np.ndarray, y_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert pixel coordinates to table millimetres.

        ``NaN`` passes through untouched, which is what the loader's "no usable value"
        marker needs.

        Args:
            x_px: Horizontal pixel coordinates.
            y_px: Vertical pixel coordinates.

        Returns:
            ``(x_mm, y_mm)`` as ``float64`` arrays of the input shape.
        """
        x = np.asarray(x_px, dtype=np.float64)
        y = np.asarray(y_px, dtype=np.float64)
        return (x - self.origin_px[0]) / self.px_per_mm, (y - self.origin_px[1]) / self.px_per_mm

    def to_px(self, x_mm: np.ndarray, y_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert table millimetres to pixel coordinates.

        The inverse direction is not decoration: the seam, the tolerance corridor and the
        Ghost trajectory are all defined in millimetres and have to be drawn on the frame.

        Args:
            x_mm: Horizontal table coordinates, in millimetres.
            y_mm: Vertical table coordinates, in millimetres.

        Returns:
            ``(x_px, y_px)`` as ``float64`` arrays of the input shape.
        """
        x = np.asarray(x_mm, dtype=np.float64)
        y = np.asarray(y_mm, dtype=np.float64)
        return self.origin_px[0] + x * self.px_per_mm, self.origin_px[1] + y * self.px_per_mm


@dataclass(frozen=True, slots=True)
class Seam:
    """A seam polyline with the per-segment quantities projection needs.

    Build one with :meth:`from_polyline`; it computes the derived arrays once, because every
    sample of every package is projected against the same seam.

    Attributes:
        points_mm: ``(M, 2)`` polyline vertices, in table millimetres.
        segment_unit: ``(M-1, 2)`` unit direction of each segment.
        segment_length_mm: ``(M-1,)`` length of each segment.
        vertex_s_mm: ``(M,)`` distance along the seam at each vertex; ``vertex_s_mm[0]`` is 0.
    """

    points_mm: np.ndarray
    segment_unit: np.ndarray
    segment_length_mm: np.ndarray
    vertex_s_mm: np.ndarray

    @classmethod
    def from_polyline(cls, points_mm: Sequence[Sequence[float]]) -> Seam:
        """Build a seam from its vertices.

        Args:
            points_mm: The polyline as ``[[x, y], ...]`` in table millimetres — exactly what
                ``exercise.json`` carries in ``seam_polyline_mm``.

        Returns:
            The seam with its segment directions, lengths and cumulative distances.

        Raises:
            ValueError: If the input is not an ``(M, 2)`` array of finite numbers, if it has
                fewer than two vertices, or if two consecutive vertices coincide — a
                zero-length segment has no direction to project onto.
        """
        points = np.asarray(points_mm, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"seam polyline must have shape (M, 2), got {points.shape}")
        if points.shape[0] < 2:
            raise ValueError(f"seam polyline needs at least 2 points, got {points.shape[0]}")
        if not np.all(np.isfinite(points)):
            bad = int(np.flatnonzero(~np.all(np.isfinite(points), axis=1))[0])
            raise ValueError(f"seam polyline vertex {bad} is not finite: {points[bad].tolist()}")

        deltas = points[1:] - points[:-1]
        lengths = np.hypot(deltas[:, 0], deltas[:, 1])
        degenerate = np.flatnonzero(lengths == 0.0)
        if degenerate.size:
            index = int(degenerate[0])
            raise ValueError(
                f"seam polyline vertices {index} and {index + 1} coincide at "
                f"{points[index].tolist()}; a zero-length segment has no direction"
            )

        return cls(
            points_mm=points,
            segment_unit=deltas / lengths[:, np.newaxis],
            segment_length_mm=lengths,
            vertex_s_mm=np.concatenate(([0.0], np.cumsum(lengths))),
        )

    @property
    def length_mm(self) -> float:
        """Total length of the seam, in millimetres."""
        return float(self.vertex_s_mm[-1])

    def point_at(self, s_mm: np.ndarray) -> np.ndarray:
        """Return the points on the polyline at the given distances along it.

        The inverse of the ``s`` half of :func:`project_to_seam`. Needed for drawing: the
        worst stretches of a seam are reported as ranges of ``s``, and they have to be shown
        on the frame. Values outside ``[0, length_mm]`` are clamped to the ends, matching how
        projection treats points past either end of the seam.

        Args:
            s_mm: Distances along the seam, in millimetres. Non-finite entries are allowed.

        Returns:
            ``(K, 2)`` ``float64`` points in table millimetres; a row is ``NaN`` where the
            requested distance was not finite.
        """
        s = np.atleast_1d(np.asarray(s_mm, dtype=np.float64))
        result = np.full((s.shape[0], 2), np.nan, dtype=np.float64)
        finite = np.isfinite(s)
        if not finite.any():
            return result

        clamped = np.clip(s[finite], 0.0, self.length_mm)
        # side="right" puts a distance that lands exactly on a vertex at the start of the
        # following segment; the last vertex is pulled back onto the final segment by the clip.
        segment = np.clip(
            np.searchsorted(self.vertex_s_mm, clamped, side="right") - 1,
            0,
            self.segment_length_mm.shape[0] - 1,
        )
        along = clamped - self.vertex_s_mm[segment]
        result[finite] = self.points_mm[segment] + self.segment_unit[segment] * along[:, np.newaxis]
        return result


@dataclass(frozen=True, slots=True)
class Projection:
    """Where each sample sits relative to the seam.

    Attributes:
        s_mm: ``(N,)`` distance travelled along the seam, in millimetres; ``NaN`` where the
            input point was not finite.
        d_mm: ``(N,)`` signed lateral deviation from the seam, in millimetres; ``NaN``
            likewise. See :func:`project_to_seam` for what the sign means.
        segment: ``(N,)`` index of the nearest polyline segment; ``-1`` where undefined.
    """

    s_mm: np.ndarray
    d_mm: np.ndarray
    segment: np.ndarray

    def __len__(self) -> int:
        """Return the number of projected samples."""
        return int(self.s_mm.shape[0])

    def __post_init__(self) -> None:
        """Check that the arrays line up and carry the expected dtypes.

        Raises:
            ValueError: If an array is not one-dimensional, lengths differ, or a dtype is not
                the one documented for that field.
        """
        expected: tuple[tuple[str, np.dtype], ...] = (
            ("s_mm", np.dtype(np.float64)),
            ("d_mm", np.dtype(np.float64)),
            ("segment", np.dtype(np.int64)),
        )
        length = int(self.s_mm.shape[0]) if self.s_mm.ndim == 1 else -1
        for name, dtype in expected:
            array: np.ndarray = getattr(self, name)
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-dimensional, got shape {array.shape}")
            if array.shape[0] != length:
                raise ValueError(
                    f"{name} has length {array.shape[0]}, expected {length} to match s_mm"
                )
            if array.dtype != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {array.dtype}")


@dataclass(frozen=True, slots=True)
class Backtrack:
    """One stretch where the electrode moved back along the seam.

    Attributes:
        start_index: First sample whose ``s`` sits below the running maximum.
        end_index: Last such sample, inclusive.
        depth_mm: Deepest retreat inside the stretch, in millimetres.
        duration_ms: Time from the first to the last sample of the stretch.
        s_peak_mm: The running maximum the electrode retreated from.
        s_lowest_mm: The smallest ``s`` reached inside the stretch.
    """

    start_index: int
    end_index: int
    depth_mm: float
    duration_ms: int
    s_peak_mm: float
    s_lowest_mm: float


def project_to_seam(x_mm: np.ndarray, y_mm: np.ndarray, seam: Seam) -> Projection:
    """Project electrode positions onto the seam polyline (assignment §3.1c).

    Each point is projected onto every segment, the parameter along the segment is clamped to
    that segment's extent, and the segment whose clamped foot is nearest wins. ``s`` is the
    distance from the start of the seam to that foot; ``d`` is the **signed distance to the
    foot itself**, not the perpendicular offset from the segment's infinite line.

    The difference matters past the ends of the seam and near vertices. For a seam
    ``(0,0) → (10,0)`` and a point ``(-3, 4)``, the nearest point of the polyline is the
    vertex ``(0,0)``, 5 mm away, while the perpendicular to the infinite line is only 4 mm.
    Taking 4 would place that point inside a ±4 mm corridor although it is 5 mm off the seam.

    **Sign.** ``d_mm > 0`` means the electrode is on the side of the seam the image's y axis
    points to — visually *below* the seam line in the frame. ``FORMAT.md`` §5 fixes the table
    axes as aligned with the image axes, x right and y **down**, so a positive cross product
    ``unit_x * w_y - unit_y * w_x`` (with ``w`` from the segment start to the point) is the
    downward side on screen. A cross product of exactly zero is taken as positive: the point
    is on the axis, ``d`` is 0, and the sign carries no information.

    Stated without reference to the frame, positive is the right-hand side of the direction
    of travel along the seam. The two readings coincide for a seam that runs left to right,
    which is the case for the supplied exercise.

    **Ties at a vertex.** A point in the wedge outside a convex vertex is equidistant from
    both adjoining segments. ``np.argmin`` keeps the first minimum, so the lower segment index
    wins. This is deterministic and does not affect ``s``: both feet are the shared vertex.

    Args:
        x_mm: ``(N,)`` electrode x coordinates in table millimetres.
        y_mm: ``(N,)`` electrode y coordinates in table millimetres.
        seam: The seam to project onto.

    Returns:
        The projection; ``s_mm`` and ``d_mm`` are ``NaN`` and ``segment`` is ``-1`` wherever
        the input point was not finite.

    Raises:
        ValueError: If the coordinate arrays are not one-dimensional or differ in length.
    """
    x = np.atleast_1d(np.asarray(x_mm, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y_mm, dtype=np.float64))
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"coordinates must be 1-dimensional, got {x.shape} and {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"x_mm and y_mm must be the same length, got {x.shape[0]} and {y.shape[0]}"
        )

    count = x.shape[0]
    s_out = np.full(count, np.nan, dtype=np.float64)
    d_out = np.full(count, np.nan, dtype=np.float64)
    segment_out = np.full(count, -1, dtype=np.int64)

    # A row of all-inf distances would make argmin return 0 and invent a nearest segment, so
    # non-finite points are excluded from the search instead of being fed into it.
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return Projection(s_mm=s_out, d_mm=d_out, segment=segment_out)

    px = x[finite]
    py = y[finite]
    segment_count = seam.segment_length_mm.shape[0]
    distance = np.empty((px.shape[0], segment_count), dtype=np.float64)
    along = np.empty_like(distance)
    cross = np.empty_like(distance)

    for index in range(segment_count):
        start_x, start_y = seam.points_mm[index]
        unit_x, unit_y = seam.segment_unit[index]
        w_x = px - start_x
        w_y = py - start_y
        clamped = np.clip(w_x * unit_x + w_y * unit_y, 0.0, seam.segment_length_mm[index])
        along[:, index] = clamped
        distance[:, index] = np.hypot(w_x - clamped * unit_x, w_y - clamped * unit_y)
        cross[:, index] = unit_x * w_y - unit_y * w_x

    nearest = np.argmin(distance, axis=1)
    rows = np.arange(px.shape[0])
    sign = np.where(cross[rows, nearest] < 0.0, -1.0, 1.0)

    # Clamped to the seam because vertex_s_mm comes from a cumulative sum: the last vertex can
    # land a rounding step past the total length, and s must never leave [0, length_mm].
    s_out[finite] = np.clip(
        seam.vertex_s_mm[nearest] + along[rows, nearest], 0.0, seam.length_mm
    )
    d_out[finite] = sign * distance[rows, nearest]
    segment_out[finite] = nearest.astype(np.int64)
    return Projection(s_mm=s_out, d_mm=d_out, segment=segment_out)


def find_backtracks(
    s_mm: np.ndarray,
    t_ms: np.ndarray,
    *,
    min_depth_mm: float = DEFAULT_MIN_BACKTRACK_DEPTH_MM,
) -> list[Backtrack]:
    """Find the stretches where the electrode moved back along the seam.

    A backtrack is a maximal run of samples whose ``s`` sits below the running maximum reached
    so far; the run is reported when its **deepest** point is at least ``min_depth_mm`` below
    that maximum.

    The threshold is applied to the depth of the run, not to the samples that define its
    extent, and the difference is not academic. Looking for runs of ``retreat > min_depth_mm``
    directly lets the noise around the rim of a dip cross the threshold repeatedly and shatter
    one real return into pieces: on ``attempt_01`` that variant reports 7 backtracks at
    ``min_depth_mm=2.0``, six of them 10–20 ms long. Thresholding the depth of a
    ``retreat > 0`` run reports the single real one, and reports the same one for every
    threshold from 1.5 to 5.0 mm.

    Non-finite ``s`` is dropped before the running maximum is taken — ``np.maximum.accumulate``
    propagates a single ``NaN`` to the whole tail of the array — and the returned indices refer
    to the original array. A gap of dropped samples therefore does not split a run in two.

    Args:
        s_mm: ``(N,)`` distance along the seam, in millimetres.
        t_ms: ``(N,)`` timestamps of the same samples, in milliseconds.
        min_depth_mm: Smallest retreat that counts, in millimetres.

    Returns:
        The backtracks in order of occurrence; an empty list for an empty, single-sample or
        monotonically advancing stream.

    Raises:
        ValueError: If the arrays are not one-dimensional or differ in length.
    """
    s = np.atleast_1d(np.asarray(s_mm, dtype=np.float64))
    times = np.atleast_1d(np.asarray(t_ms))
    if s.ndim != 1 or times.ndim != 1:
        raise ValueError(f"s_mm and t_ms must be 1-dimensional, got {s.shape} and {times.shape}")
    if s.shape[0] != times.shape[0]:
        raise ValueError(
            f"s_mm and t_ms must be the same length, got {s.shape[0]} and {times.shape[0]}"
        )

    original = np.flatnonzero(np.isfinite(s))
    if original.size < 2:
        return []

    known = s[original]
    running = np.maximum.accumulate(known)
    retreating = (running - known) > 0.0

    backtracks: list[Backtrack] = []
    for first, last in _runs_of_true(retreating):
        peak = float(running[first])
        lowest = float(known[first : last + 1].min())
        if peak - lowest < min_depth_mm:
            continue
        start_index = int(original[first])
        end_index = int(original[last])
        backtracks.append(
            Backtrack(
                start_index=start_index,
                end_index=end_index,
                depth_mm=peak - lowest,
                duration_ms=int(times[end_index] - times[start_index]),
                s_peak_mm=peak,
                s_lowest_mm=lowest,
            )
        )
    return backtracks


def _runs_of_true(flags: np.ndarray) -> list[tuple[int, int]]:
    """Split a boolean array into maximal runs of ``True``.

    Args:
        flags: One-dimensional boolean array.

    Returns:
        ``(first, last)`` index pairs, both inclusive, in order.
    """
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(start), int(stop) - 1) for start, stop in zip(edges[::2], edges[1::2])]
