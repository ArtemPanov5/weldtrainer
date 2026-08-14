"""Resampling a pass onto a common ``s`` grid and differencing it against the Ghost.

This is the assignment's §3.1d and nothing more. It takes what geometry produced per sample
— the distance along the seam ``s`` and the lateral deviation ``d`` — bins it onto a grid of
1 mm cells, derives the speed in each cell from the time spent there, and subtracts the
instructor's pass cell by cell to give ``d(s)``, ``delta_angle(s)``, ``delta_dist(s)`` and
``delta_speed(s)``.

Like geometry, this layer knows nothing about tolerances. ``angle_range_deg``,
``dist_range_mm``, ``speed_range_mm_s``, ``corridor_halfwidth_mm`` and ``weights`` describe
what counts as *good welding* and belong to scoring; nothing here reads ``exercise.json`` at
all — the grid is built over a :class:`~weldtrainer.domain.geometry.Seam` that already exists.

Two properties downstream code depends on:

* the cell widths sum to the exact seam length, tail cell included, so a share of length can
  be computed by weighting cells by width;
* coverage is answered **per field**, because a cell may have coordinates and no angle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from weldtrainer.domain.geometry import Projection, Seam
from weldtrainer.domain.models import MetricsStream

DEFAULT_GRID_STEP_MM: Final[float] = 1.0
"""Spacing of the common longitudinal grid, in millimetres.

Not a tuned number and not a threshold: the assignment fixes it in §3.1d, which asks for both
passes to be brought "to a common grid over ``s`` (step 1 mm)". It is named rather than
inlined because the cell width is also the numerator of the speed formula, so the same value
has to appear in two places that must never drift apart.
"""

GRIDDED_FIELDS: Final[tuple[str, ...]] = ("d_mm", "angle_deg", "dist_mm", "speed_mm_s")
"""The per-cell quantities whose coverage can be asked for by name."""

_MS_PER_S: Final[float] = 1000.0


@dataclass(frozen=True, slots=True)
class SeamGrid:
    """A partition of the seam into cells of equal width, plus a narrower tail.

    A seam is almost never an exact multiple of the step — the supplied exercise is
    192.129244 mm long — so the remainder becomes one short final cell instead of being
    dropped or absorbed. Dropping it would leave the cell widths summing to less than the
    seam, and scoring divides by that sum to get a share of length.

    Attributes:
        edges_mm: ``(K+1,)`` cell boundaries; ``edges_mm[0]`` is 0 and ``edges_mm[-1]`` is the
            seam length.
        centres_mm: ``(K,)`` cell midpoints.
        width_mm: ``(K,)`` cell widths; all equal the step except possibly the last.
    """

    edges_mm: np.ndarray
    centres_mm: np.ndarray
    width_mm: np.ndarray

    def __post_init__(self) -> None:
        """Check that the three arrays describe the same partition.

        Raises:
            ValueError: If an array is not a one-dimensional ``float64`` array, if the derived
                arrays are not one shorter than the edges, or if there is not at least one
                cell.
        """
        for name in ("edges_mm", "centres_mm", "width_mm"):
            array: np.ndarray = getattr(self, name)
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-dimensional, got shape {array.shape}")
            if array.dtype != np.dtype(np.float64):
                raise ValueError(f"{name} must have dtype float64, got {array.dtype}")
        if self.edges_mm.shape[0] < 2:
            raise ValueError(f"a grid needs at least 2 edges, got {self.edges_mm.shape[0]}")
        expected = self.edges_mm.shape[0] - 1
        for name in ("centres_mm", "width_mm"):
            array = getattr(self, name)
            if array.shape[0] != expected:
                raise ValueError(
                    f"{name} has length {array.shape[0]}, expected {expected} to match edges_mm"
                )

    @classmethod
    def over(cls, seam: Seam, *, step_mm: float = DEFAULT_GRID_STEP_MM) -> SeamGrid:
        """Build the grid covering a seam end to end.

        The edges are built as ``arange(full + 1) * step`` with the remainder appended, rather
        than as ``arange(0, length, step)``: the latter includes or drops its last element
        depending on rounding when the length is not a multiple of the step.

        Args:
            seam: The seam to partition.
            step_mm: Cell width, in millimetres.

        Returns:
            The grid; its last cell is narrower than ``step_mm`` unless the seam length is a
            multiple of the step, and a seam shorter than one step yields a single cell.

        Raises:
            ValueError: If ``step_mm`` is not a positive finite number.
        """
        if not np.isfinite(step_mm) or step_mm <= 0:
            raise ValueError(f"step_mm must be a positive finite number, got {step_mm!r}")

        length = seam.length_mm
        full = int(np.floor(length / step_mm))
        edges = np.arange(full + 1, dtype=np.float64) * step_mm
        if edges[-1] < length:
            edges = np.append(edges, length)

        return cls(
            edges_mm=edges,
            centres_mm=(edges[:-1] + edges[1:]) / 2.0,
            width_mm=np.diff(edges),
        )

    def __len__(self) -> int:
        """Return the number of cells."""
        return int(self.width_mm.shape[0])

    @property
    def length_mm(self) -> float:
        """Total length covered by the grid, in millimetres."""
        return float(self.edges_mm[-1])

    def cell_of(self, s_mm: np.ndarray) -> np.ndarray:
        """Map distances along the seam to cell indices.

        A distance that lands exactly on a boundary belongs to the cell to its right, so that
        consecutive cells never both claim the same sample. The one exception is the seam
        length itself, which has no cell to its right and is kept in the last cell.

        Distances outside ``[0, length_mm]`` do not occur in a projection — geometry clamps
        them — but are handled anyway, by clamping to the first or last cell.

        Args:
            s_mm: Distances along the seam, in millimetres. Non-finite entries are allowed.

        Returns:
            ``(N,)`` ``int64`` cell indices, ``-1`` wherever the distance was not finite.
        """
        s = np.atleast_1d(np.asarray(s_mm, dtype=np.float64))
        result = np.full(s.shape[0], -1, dtype=np.int64)
        finite = np.isfinite(s)
        if not finite.any():
            return result

        index = np.searchsorted(self.edges_mm, s[finite], side="right") - 1
        result[finite] = np.clip(index, 0, len(self) - 1).astype(np.int64)
        return result


@dataclass(frozen=True, slots=True)
class GriddedPass:
    """One pass reduced to per-cell values on a grid.

    Every array has one entry per cell and carries ``NaN`` (or a zero count) where the pass
    left that cell without data. See :func:`grid_pass` for how the values are derived.

    Attributes:
        grid: The grid the values live on.
        d_mm: ``(K,)`` median lateral deviation from the seam axis.
        angle_deg: ``(K,)`` median electrode angle.
        dist_mm: ``(K,)`` median distance to the workpiece.
        speed_mm_s: ``(K,)`` cell width divided by the time spent in the cell; ``NaN`` where
            the cell was crossed while the stream was down, see :func:`grid_pass`.
        sample_count: ``(K,)`` ``int64`` number of samples that landed in the cell.
        dwell_ms: ``(K,)`` total time spent in the cell, in milliseconds.
        traversed_unsampled: ``(K,)`` ``bool``, ``True`` in a cell the electrode crossed
            without the stream ever measuring it — the time spent there is unknown, so the
            cell has no speed.
    """

    grid: SeamGrid
    d_mm: np.ndarray
    angle_deg: np.ndarray
    dist_mm: np.ndarray
    speed_mm_s: np.ndarray
    sample_count: np.ndarray
    dwell_ms: np.ndarray
    traversed_unsampled: np.ndarray

    def __len__(self) -> int:
        """Return the number of cells."""
        return len(self.grid)

    def __post_init__(self) -> None:
        """Check that every array matches the grid and carries the expected dtype.

        Raises:
            ValueError: If an array is not one-dimensional, does not have one entry per cell,
                or does not have the dtype documented for that field.
        """
        expected: tuple[tuple[str, np.dtype], ...] = (
            ("d_mm", np.dtype(np.float64)),
            ("angle_deg", np.dtype(np.float64)),
            ("dist_mm", np.dtype(np.float64)),
            ("speed_mm_s", np.dtype(np.float64)),
            ("sample_count", np.dtype(np.int64)),
            ("dwell_ms", np.dtype(np.float64)),
            ("traversed_unsampled", np.dtype(np.bool_)),
        )
        cells = len(self.grid)
        for name, dtype in expected:
            array: np.ndarray = getattr(self, name)
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-dimensional, got shape {array.shape}")
            if array.shape[0] != cells:
                raise ValueError(
                    f"{name} has length {array.shape[0]}, expected {cells} to match the grid"
                )
            if array.dtype != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {array.dtype}")

    def covered(self, field: str) -> np.ndarray:
        """Report which cells carry a value for one field.

        Coverage is per field on purpose. A cell can have coordinates and no angle: in
        ``attempt_02`` the rangefinder and the angle sensor drop out for 71 consecutive
        samples while the camera keeps tracking the electrode, and two cells fall entirely
        inside that stretch. Their ``d_mm`` and ``speed_mm_s`` are measured; their
        ``angle_deg`` and ``dist_mm`` are not.

        Args:
            field: One of :data:`GRIDDED_FIELDS`.

        Returns:
            ``(K,)`` boolean mask, ``True`` where the field has a finite value.

        Raises:
            ValueError: If the field name is not one of :data:`GRIDDED_FIELDS`.
        """
        return np.isfinite(self._values(field))

    def coverage(self, field: str) -> float:
        """Report the share of the seam length on which one field is known.

        Weighted by cell width rather than counted in cells: the tail cell of the supplied
        exercise is 0.129 mm wide, and counting it as a whole cell would overstate its
        contribution eightfold.

        Args:
            field: One of :data:`GRIDDED_FIELDS`.

        Returns:
            The covered share of the seam length, between 0 and 1.

        Raises:
            ValueError: If the field name is not one of :data:`GRIDDED_FIELDS`.
        """
        width = self.grid.width_mm
        return float(width[self.covered(field)].sum() / width.sum())

    def _values(self, field: str) -> np.ndarray:
        """Return the per-cell array of a field, by name.

        Args:
            field: One of :data:`GRIDDED_FIELDS`.

        Returns:
            The array held under that name.

        Raises:
            ValueError: If the field name is not one of :data:`GRIDDED_FIELDS`.
        """
        if field not in GRIDDED_FIELDS:
            raise ValueError(
                f"unknown field {field!r}; expected one of {', '.join(GRIDDED_FIELDS)}"
            )
        values: np.ndarray = getattr(self, field)
        return values


@dataclass(frozen=True, slots=True)
class GhostComparison:
    """An attempt and the instructor's pass on one grid, with their differences.

    Note the asymmetry, which comes from §3.1d: the curves asked for are ``d(s)``,
    ``delta_angle(s)``, ``delta_dist(s)`` and ``delta_speed(s)``. Lateral deviation is already
    a deviation — from the seam axis — so it is reported as it is, while angle, distance and
    speed are absolute measurements that only mean something next to a reference.

    Attributes:
        grid: The grid shared by both passes.
        attempt: The student's pass.
        ghost: The instructor's pass.
        d_mm: ``(K,)`` the attempt's lateral deviation, **not** a difference.
        delta_angle_deg: ``(K,)`` attempt minus ghost.
        delta_dist_mm: ``(K,)`` attempt minus ghost.
        delta_speed_mm_s: ``(K,)`` attempt minus ghost.
    """

    grid: SeamGrid
    attempt: GriddedPass
    ghost: GriddedPass
    d_mm: np.ndarray
    delta_angle_deg: np.ndarray
    delta_dist_mm: np.ndarray
    delta_speed_mm_s: np.ndarray

    def __len__(self) -> int:
        """Return the number of cells."""
        return len(self.grid)

    def both_covered(self, field: str) -> np.ndarray:
        """Report which cells carry a value for one field in *both* passes.

        This is the mask a difference is meaningful on: everywhere else the difference is
        ``NaN``, either because the student's sensor dropped out or because the instructor
        never went there.

        Args:
            field: One of :data:`GRIDDED_FIELDS`.

        Returns:
            ``(K,)`` boolean mask.

        Raises:
            ValueError: If the field name is not one of :data:`GRIDDED_FIELDS`.
        """
        return self.attempt.covered(field) & self.ghost.covered(field)


def grid_pass(
    projection: Projection,
    stream: MetricsStream,
    grid: SeamGrid,
) -> GriddedPass:
    """Reduce one pass to per-cell values on the common grid (assignment §3.1d).

    **Values are medians over every sample in the cell**, no matter how many times the
    electrode passed through it. In ``attempt_01`` the welder retreats 12.6 mm and comes back,
    so part of the seam is covered three times; the median is robust to the coordinate noise,
    needs no rule for splitting the stream into passes — which would be one more threshold —
    and matches how the seam is scored, by share of length: every millimetre of seam has to
    yield exactly one verdict however many times it was welded. Samples whose value is missing
    are excluded from that field's median only, so a sample with good coordinates and a null
    angle still counts towards ``d_mm``.

    **Speed is the cell width divided by the time spent in the cell**, not a derivative of
    ``s`` over consecutive samples. The per-sample displacement in the kit scatters by
    0.09–0.27 mm while the true advance between two samples 10 ms apart is only
    0.025–0.035 mm, so a difference of neighbours measures the tracking noise and not the
    motion: taken frame to frame the median speed comes out at 10–33 mm/s against the
    exercise's band of 1.5–4.0 mm/s, and the instructor's own pass — the reference for
    correct welding — lands inside that band in 8.6 % of its samples. A metric the reference
    fails is a broken metric. Dwell time repairs it without a smoothing window or any other
    new constant: the width is given by the assignment and the time is measured. It is also
    the physically meaningful quantity, since heat input per unit length is inversely
    proportional to travel speed, so a stretch welded three times really was traversed slowly.

    Each sample is credited with its own share of time, half of each neighbouring interval::

        dt[0]  = (t[1] - t[0]) / 2
        dt[i]  = (t[i + 1] - t[i - 1]) / 2
        dt[-1] = (t[-1] - t[-2]) / 2

    so that ``dt`` sums to exactly ``t[-1] - t[0]``: time is neither created nor lost.
    Samples whose ``s`` is not finite are left out of the cells entirely — of both
    ``dwell_ms`` and ``sample_count`` — though their share of time still exists in the
    recording, so the dwell of a stream with holes sums to less than its duration.

    **A cell crossed while the stream was down has no speed.** Dwell time only measures a
    traversal it covers end to end, so a cell the electrode passed through during a gap in
    the stream is reported with ``NaN`` speed and flagged in ``traversed_unsampled``. Such a
    cell announces itself without a threshold: two consecutive samples that land in
    non-adjacent cells prove that every cell strictly between them was crossed and never
    measured. In ``attempt_02`` the stream stops for 490 ms between ``s = 39.65`` and
    ``s = 41.75``, so cell 40 is crossed inside the hole; the one sample that did fall in it
    is a noise excursion from *before* the hole, and its 10 ms turned the width of the cell
    into 100.00 mm/s against an exercise that allows 4.0. Detection compares cell indices
    only, so ordinary jitter between neighbouring cells (a difference of 0 or 1) never trips
    it.

    The other per-cell values of a flagged cell are left alone: its ``d_mm``, ``angle_deg``
    and ``dist_mm`` are medians of samples that really were measured there. It is the
    *duration* that is unknown, because duration needs the cell covered in time and not
    merely visited. Since :meth:`GriddedPass.covered` asks whether a value is finite, a
    flagged cell drops out of the speed coverage on its own — a stretch with no data is
    neither penalised nor credited, it leaves the denominator.

    Args:
        projection: The pass projected onto the seam, from
            :func:`~weldtrainer.domain.geometry.project_to_seam`.
        stream: The metrics of the same package, sample for sample.
        grid: The grid to reduce onto.

    Returns:
        The per-cell values; ``NaN`` and a zero count in cells the pass never reached, and
        ``NaN`` speed in a cell whose samples all share one timestamp or that was crossed
        while the stream was down.

    Raises:
        ValueError: If the projection and the stream have different lengths.
    """
    if len(projection) != len(stream):
        raise ValueError(
            f"projection and stream must be the same length, got {len(projection)} "
            f"and {len(stream)}"
        )

    cells = len(grid)
    d_mm = np.full(cells, np.nan, dtype=np.float64)
    angle_deg = np.full(cells, np.nan, dtype=np.float64)
    dist_mm = np.full(cells, np.nan, dtype=np.float64)
    speed_mm_s = np.full(cells, np.nan, dtype=np.float64)
    sample_count = np.zeros(cells, dtype=np.int64)
    dwell_ms = np.zeros(cells, dtype=np.float64)

    cell_of_sample = grid.cell_of(projection.s_mm)
    placed = np.flatnonzero(cell_of_sample >= 0)
    if placed.size == 0:
        return GriddedPass(
            grid=grid,
            d_mm=d_mm,
            angle_deg=angle_deg,
            dist_mm=dist_mm,
            speed_mm_s=speed_mm_s,
            sample_count=sample_count,
            dwell_ms=dwell_ms,
            traversed_unsampled=np.zeros(cells, dtype=np.bool_),
        )

    target = cell_of_sample[placed]
    traversed_unsampled = _cells_skipped_between_samples(target, cells)
    # np.add.at rather than dwell_ms[target] += ...: a cell visited by several samples appears
    # in target more than once, and buffered assignment would keep only the last of them.
    np.add.at(dwell_ms, target, _sample_durations_ms(stream.t_ms)[placed])
    sample_count = np.bincount(target, minlength=cells).astype(np.int64)

    order = np.argsort(target, kind="stable")
    by_cell = placed[order]
    sorted_cells = target[order]
    all_cells = np.arange(cells)
    starts = np.searchsorted(sorted_cells, all_cells, side="left")
    stops = np.searchsorted(sorted_cells, all_cells, side="right")
    for index in range(cells):
        if starts[index] == stops[index]:
            continue
        samples = by_cell[starts[index] : stops[index]]
        d_mm[index] = _median_of_known(projection.d_mm[samples])
        angle_deg[index] = _median_of_known(stream.angle_deg[samples])
        dist_mm[index] = _median_of_known(stream.dist_mm[samples])

    # A cell whose samples all carry one timestamp has no duration to divide by; leaving the
    # division to produce inf would report an infinitely fast pass instead of an unknown one.
    moving = dwell_ms > 0.0
    speed_mm_s[moving] = grid.width_mm[moving] / (dwell_ms[moving] / _MS_PER_S)
    # After the division, not instead of it: the dwell of a cell crossed inside a hole is a
    # real measurement of the samples that happened to fall in it, it is simply not the time
    # the crossing took.
    speed_mm_s[traversed_unsampled] = np.nan

    return GriddedPass(
        grid=grid,
        d_mm=d_mm,
        angle_deg=angle_deg,
        dist_mm=dist_mm,
        speed_mm_s=speed_mm_s,
        sample_count=sample_count,
        dwell_ms=dwell_ms,
        traversed_unsampled=traversed_unsampled,
    )


def compare_to_ghost(attempt: GriddedPass, ghost: GriddedPass) -> GhostComparison:
    """Difference an attempt against the instructor's pass, cell by cell (assignment §3.1d).

    Differences are ``attempt - ghost`` and come out ``NaN`` wherever either side is unknown,
    which is what ordinary ``NaN`` arithmetic already does. ``d_mm`` is passed through from the
    attempt rather than differenced — see :class:`GhostComparison`.

    Args:
        attempt: The student's pass.
        ghost: The instructor's pass, reduced onto the same grid.

    Returns:
        The comparison.

    Raises:
        ValueError: If the two passes sit on different grids. Different grids mean different
            seams, and therefore different exercises: subtracting one from the other would
            silently line up cells that are nowhere near each other on the workpiece.
    """
    if not np.array_equal(attempt.grid.edges_mm, ghost.grid.edges_mm):
        raise ValueError(
            "attempt and ghost are on different grids "
            f"({len(attempt.grid)} cells over {attempt.grid.length_mm:.6f} mm against "
            f"{len(ghost.grid)} cells over {ghost.grid.length_mm:.6f} mm); "
            "both passes must be gridded over the same seam"
        )

    return GhostComparison(
        grid=attempt.grid,
        attempt=attempt,
        ghost=ghost,
        d_mm=attempt.d_mm,
        delta_angle_deg=attempt.angle_deg - ghost.angle_deg,
        delta_dist_mm=attempt.dist_mm - ghost.dist_mm,
        delta_speed_mm_s=attempt.speed_mm_s - ghost.speed_mm_s,
    )


def _sample_durations_ms(t_ms: np.ndarray) -> np.ndarray:
    """Split the duration of a recording between its samples.

    Each sample gets half of the interval before it and half of the interval after it; the
    first and last get one half each, which is what makes the result sum to exactly
    ``t_ms[-1] - t_ms[0]``.

    Args:
        t_ms: ``(N,)`` timestamps, in milliseconds.

    Returns:
        ``(N,)`` ``float64`` durations. All zero for a stream of fewer than two samples,
        where there is no interval to share out.
    """
    times = np.asarray(t_ms, dtype=np.float64)
    count = times.shape[0]
    durations = np.zeros(count, dtype=np.float64)
    if count < 2:
        return durations

    durations[0] = (times[1] - times[0]) / 2.0
    durations[-1] = (times[-1] - times[-2]) / 2.0
    if count > 2:
        durations[1:-1] = (times[2:] - times[:-2]) / 2.0
    return durations


def _cells_skipped_between_samples(cells_of_samples: np.ndarray, cell_count: int) -> np.ndarray:
    """Find the cells the electrode crossed without a single sample landing in them.

    Two consecutive samples that fall in non-adjacent cells bracket a stretch the electrode
    must have travelled through — in either direction — while the stream said nothing. Only
    the cells strictly between them are flagged: the two end cells were sampled.

    No threshold is involved, and none is needed. The comparison is between cell indices, so
    coordinate noise that rocks the electrode across one boundary gives a difference of 0 or
    1 and is ignored, while the 490 ms hole of ``attempt_02`` jumps from cell 39 to cell 41
    and flags cell 40.

    Args:
        cells_of_samples: Cell index of each *placed* sample, in stream order. Samples with
            no cell must already have been removed, so that the pairs compared are the
            consecutive pairs of what is left.
        cell_count: Number of cells in the grid.

    Returns:
        ``(K,)`` boolean mask over the grid.
    """
    flags = np.zeros(cell_count, dtype=np.bool_)
    if cells_of_samples.shape[0] < 2:
        return flags

    lower = np.minimum(cells_of_samples[:-1], cells_of_samples[1:])
    upper = np.maximum(cells_of_samples[:-1], cells_of_samples[1:])
    for jump in np.flatnonzero(upper - lower > 1):
        flags[lower[jump] + 1 : upper[jump]] = True
    return flags


def _median_of_known(values: np.ndarray) -> float:
    """Return the median of the finite entries of an array.

    The non-finite entries are dropped before the median instead of being handed to
    ``np.nanmedian``, which prints a ``RuntimeWarning`` for a slice that is entirely ``NaN`` —
    a slice that occurs for every cell inside a sensor dropout.

    Args:
        values: The values of one field inside one cell.

    Returns:
        The median, or ``NaN`` if nothing in the cell was measured.
    """
    known = values[np.isfinite(values)]
    return float(np.median(known)) if known.size else float("nan")
