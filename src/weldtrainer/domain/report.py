"""The one-page report of a pass (assignment §3.1f) and the worst stretches of seam.

The page is a single matplotlib figure: the header and the scores are :meth:`Figure.text`,
the metric curves are axes on that same figure, and writing it out is one
:meth:`Figure.savefig`. That is what makes "one page" a property of the construction rather
than a happy accident — there is exactly one figure, so there can be exactly one page.

**No pyplot, and the Agg canvas attached by hand.** pyplot keeps a global registry of figures
and asks the rcParams which GUI backend to open; neither is wanted in a domain module that CI
runs on a machine with no display. :class:`~matplotlib.figure.Figure` plus
:class:`~matplotlib.backends.backend_agg.FigureCanvasAgg` has no global state at all, and
matplotlib still swaps in the PDF canvas by itself when the filename asks for one.

Like every other module under ``domain/``, this one imports no Qt and holds no number out of
``exercise.json``: every tolerance band drawn on the page comes from
:func:`~weldtrainer.domain.scoring.parameter_bounds`, and every weight from
:func:`~weldtrainer.domain.scoring.score_pass`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from weldtrainer.domain.grid import GhostComparison, GriddedPass
from weldtrainer.domain.models import Exercise, LoadedPackage
from weldtrainer.domain.scoring import (
    PARAMETER_NAMES,
    AttemptScore,
    parameter_bounds,
    score_pass,
)

PAGE_SIZE_IN: Final[tuple[float, float]] = (8.27, 11.69)
"""A4 portrait, in inches. A page size, not a tuning constant."""

# The vertical budget of the page, in figure coordinates, top to bottom. Gathered here rather
# than spread over the drawing functions because the blocks have to be laid out against each
# other: text is placed by its top edge and grows downwards, so every band below it depends on
# how many lines the one above it took.
_LEFT: Final[float] = 0.06
_RIGHT: Final[float] = 0.96
_Y_TITLE: Final[float] = 0.972
_Y_HEADER: Final[float] = 0.944
_Y_RULE_HEADER: Final[float] = 0.850
_Y_SCORE_HEADING: Final[float] = 0.840
_Y_TOTAL: Final[float] = 0.818
_Y_TOTAL_LABEL: Final[float] = 0.780
_Y_SCORE_TABLE: Final[float] = 0.821
_Y_RULE_SCORE: Final[float] = 0.734
_Y_NOTE: Final[float] = 0.726
_Y_LEGEND: Final[float] = 0.700
_Y_PANELS_TOP: Final[float] = 0.680
_Y_PANELS_BOTTOM: Final[float] = 0.235
_Y_RULE_SEGMENTS: Final[float] = 0.190
_Y_SEGMENTS_HEADING: Final[float] = 0.178
_Y_SEGMENTS: Final[float] = 0.152
_Y_FOOTER: Final[float] = 0.030
_X_SCORE_TABLE: Final[float] = 0.30

_Y_MARGIN: Final[float] = 0.08
"""Breathing room above and below what a panel has to show, as a share of its own span."""

_ATTEMPT_COLOUR: Final[str] = "#1f4e9c"
_GHOST_COLOUR: Final[str] = "#c05a00"
_BAND_COLOUR: Final[str] = "#2f7d32"
_RULE_COLOUR: Final[str] = "#b0b0b0"


@dataclass(frozen=True, slots=True)
class WorstSegment:
    """A continuous stretch of seam on which at least one weighted parameter was out of range.

    Attributes:
        s_from_mm: Distance along the seam where the stretch begins.
        s_to_mm: Distance along the seam where it ends.
        length_mm: Length of the stretch; the sum of its cell widths, which is also
            ``s_to_mm - s_from_mm``.
        failing: Names of the parameters that were out of tolerance somewhere in the stretch,
            in :data:`~weldtrainer.domain.scoring.PARAMETER_NAMES` order. Never empty.
    """

    s_from_mm: float
    s_to_mm: float
    length_mm: float
    failing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Panel:
    """One metric panel of the page.

    Attributes:
        parameter: The scored parameter drawn here, by its name in ``weights``. The array it
            is read from is not stored: it comes from
            :attr:`~weldtrainer.domain.scoring.ParameterScore.field`, so this module keeps no
            second copy of the correspondence that :mod:`weldtrainer.domain.scoring` owns.
        delta_attr: The :class:`~weldtrainer.domain.grid.GhostComparison` attribute shown in
            delta mode. For ``trajectory`` this is ``d_mm``, which is not a difference —
            §3.1d asks for the lateral deviation itself, and the comparison passes it through.
        banded_in_delta: Whether the tolerance band still means something once the panel shows
            differences. True only for ``trajectory``, for the same reason.
        label: Y-axis label with units, in absolute mode.
        delta_label: Y-axis label with units, in delta mode.
    """

    parameter: str
    delta_attr: str
    banded_in_delta: bool
    label: str
    delta_label: str


_PANELS: Final[tuple[_Panel, ...]] = (
    _Panel("trajectory", "d_mm", True, "d, mm", "d, mm"),
    _Panel("angle", "delta_angle_deg", False, "angle, deg", "Δangle, deg"),
    _Panel("distance", "delta_dist_mm", False, "dist, mm", "Δdist, mm"),
    _Panel("speed", "delta_speed_mm_s", False, "speed, mm/s", "Δspeed, mm/s"),
)


def worst_segments(
    gridded: GriddedPass,
    exercise: Exercise,
    *,
    limit: int = 3,
) -> tuple[WorstSegment, ...]:
    """Find the longest continuous stretches of seam that fell out of tolerance (§3.1f).

    A cell is bad when **any** weighted parameter was measured there and landed outside its
    band. Neighbouring bad cells are glued into one stretch, and the stretches are ranked by
    total length, longest first; ties go to the stretch that fails more parameters at once,
    and a tie there keeps the order along the seam. No threshold is involved anywhere: the
    verdict per cell is the same in-range test the score uses, and "adjacent" is a property of
    the grid, not a distance to be tuned.

    **Only weighted parameters count.** A parameter the config gives no weight was deliberately
    excluded from the assessment, and naming it as the reason a stretch is "worst" would
    contradict the very file that excluded it. A parameter with no data in a cell is not a
    violation either — the same rule as
    :func:`~weldtrainer.domain.scoring.per_sample_violations`, and for the same reason: a
    sensor that dropped out is not a mistake the welder made.

    Args:
        gridded: The pass reduced onto the seam grid.
        exercise: The parsed ``exercise.json``; the source of both the bands and the weights.
        limit: How many stretches to return, longest first.

    Returns:
        Up to ``limit`` stretches, longest first. Empty when nothing was out of tolerance —
        which happens: three of ``ghost_01``'s four parameters are clean end to end.

    Raises:
        ValueError: If the exercise cannot be scored against this grid; see
            :func:`~weldtrainer.domain.scoring.score_pass` for the cases.
    """
    if limit <= 0:
        return ()

    # score_pass rather than a table of our own: it answers both questions this function has
    # about a parameter — which array measures it, and what the config weights it — and
    # leaves this module with no copy of either.
    scores = score_pass(gridded, exercise)
    cells = len(gridded)
    out_of_range: dict[str, np.ndarray] = {}
    for name in PARAMETER_NAMES:
        parameter = scores.by_name(name)
        if parameter.weight <= 0.0:
            continue
        out_of_range[name] = _outside(
            getattr(gridded, parameter.field), *parameter_bounds(exercise, name)
        )

    bad = np.zeros(cells, dtype=np.bool_)
    for flags in out_of_range.values():
        bad |= flags

    edges = gridded.grid.edges_mm
    segments: list[WorstSegment] = []
    for start, stop in _runs_of_true(bad):
        failing = tuple(
            name
            for name, flags in out_of_range.items()
            if bool(flags[start:stop].any())
        )
        segments.append(
            WorstSegment(
                s_from_mm=float(edges[start]),
                s_to_mm=float(edges[stop]),
                length_mm=float(gridded.grid.width_mm[start:stop].sum()),
                failing=failing,
            )
        )
    # A stable sort, so that two stretches of the same length failing the same number of
    # parameters stay in the order they occur along the seam.
    segments.sort(key=lambda segment: (-segment.length_mm, -len(segment.failing)))
    return tuple(segments[:limit])


def render_report(
    path: Path,
    *,
    package: LoadedPackage,
    exercise: Exercise,
    gridded: GriddedPass,
    score: AttemptScore,
    comparison: GhostComparison | None = None,
    deltas: bool = False,
) -> None:
    """Write the one-page report of a pass (assignment §3.1f).

    Top to bottom: the header (student, exercise, date, source parameters), the integral score
    with the per-parameter breakdown beside it, four metric panels over a shared ``s`` axis,
    and the worst stretches of seam. The file format follows the suffix of ``path`` —
    matplotlib writes ``.pdf`` and ``.png`` from the same figure.

    ``NaN`` is drawn as a gap, because that is what a line plot does with it and because a
    straight line across a sensor dropout would invent data that was never measured.

    Args:
        path: Where to write the page; the suffix picks the format.
        package: The loaded package, read for the header only.
        exercise: The parsed ``exercise.json``; the only source of the tolerance bands.
        gridded: The pass reduced onto the seam grid.
        score: The scores of that pass, from
            :func:`~weldtrainer.domain.scoring.score_pass`.
        comparison: The same pass differenced against the instructor's, from
            :func:`~weldtrainer.domain.grid.compare_to_ghost`. When given, every panel also
            carries the reference curve.
        deltas: Show the differences of §3.1d instead of the measured values. Ignored, with a
            note on the page, when there is no ``comparison`` to take differences from.

    Raises:
        ValueError: If ``comparison`` sits on a different grid than ``gridded``, or if the
            exercise cannot be scored against this grid (see :func:`worst_segments`).
        OSError: If the file cannot be written.
    """
    if comparison is not None and not np.array_equal(
        comparison.grid.edges_mm, gridded.grid.edges_mm
    ):
        raise ValueError(
            "the comparison is on a different grid than the pass "
            f"({len(comparison.grid)} cells over {comparison.grid.length_mm:.6f} mm against "
            f"{len(gridded)} cells over {gridded.grid.length_mm:.6f} mm)"
        )

    show_deltas = deltas and comparison is not None
    segments = worst_segments(gridded, exercise)

    figure = Figure(figsize=PAGE_SIZE_IN)
    # Attached explicitly so that nothing here depends on the rcParams' choice of backend;
    # savefig swaps in the PDF canvas on its own when the suffix asks for one.
    FigureCanvasAgg(figure)

    _draw_header(figure, package, exercise, gridded)
    _draw_scores(figure, score, exercise)
    _draw_note(figure, deltas=deltas, has_comparison=comparison is not None)
    _draw_panels(
        figure,
        exercise=exercise,
        gridded=gridded,
        score=score,
        comparison=comparison,
        show_deltas=show_deltas,
    )
    _draw_segments(figure, segments)
    _draw_footer(figure, gridded)

    figure.savefig(path)


def _draw_header(
    figure: Figure,
    package: LoadedPackage,
    exercise: Exercise,
    gridded: GriddedPass,
) -> None:
    """Write the header block: who welded what, when, and with which source settings.

    Args:
        figure: The page.
        package: The loaded package.
        exercise: The parsed ``exercise.json``.
        gridded: The pass on the grid, read for the cell count.
    """
    meta = package.meta
    figure.text(
        _LEFT,
        _Y_TITLE,
        f"Pass report — {meta.attempt_id}",
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    lines = (
        f"Student:   {meta.student_name}",
        f"Exercise:  {exercise.exercise_id} — {exercise.title}",
        f"Recorded:  {meta.recorded_at}",
        f"Source:    {_source_params(meta.source_params)}",
        f"Pass:      {meta.package_type}, {len(package.stream)} samples, "
        f"{len(gridded)} grid cells",
    )
    figure.text(_LEFT, _Y_HEADER, "\n".join(lines), fontsize=9, va="top", linespacing=1.6)
    _rule(figure, _Y_RULE_HEADER)


def _source_params(source_params: dict[str, object]) -> str:
    """Format the welding source settings for the header.

    Rendered generically from whatever ``meta.json`` carries, rather than by looking for
    ``current_A``, ``voltage_V`` and ``electrode_mm`` by name: the format allows a source to
    record more, and a header that silently drops a recorded setting is worse than one that
    prints a key the reader has to interpret.

    Args:
        source_params: The ``source_params`` object of ``meta.json``.

    Returns:
        The settings as ``key=value`` pairs, or a dash when the package recorded none.
    """
    if not source_params:
        return "—"
    return ", ".join(f"{key}={value}" for key, value in source_params.items())


def _draw_scores(figure: Figure, score: AttemptScore, exercise: Exercise) -> None:
    """Write the integral score and the per-parameter breakdown.

    Args:
        figure: The page.
        score: The scores of the pass.
        exercise: The parsed ``exercise.json``, read for the rule name and the bands.
    """
    figure.text(
        _LEFT,
        _Y_SCORE_HEADING,
        f"Score ({exercise.score_rule})",
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    figure.text(
        _LEFT, _Y_TOTAL, _number(score.total, 4), fontsize=30, fontweight="bold", va="top"
    )
    figure.text(_LEFT, _Y_TOTAL_LABEL, "integral", fontsize=9, va="top", color="#555555")

    header = f"{'parameter':<11}{'score':>10}{'weight':>9}{'coverage':>11}{'tolerance':>18}"
    rows = [header]
    for parameter in score.parameters:
        low, high = parameter_bounds(exercise, parameter.name)
        rows.append(
            f"{parameter.name:<11}"
            f"{_number(parameter.score, 6):>10}"
            f"{parameter.weight:>9.2f}"
            f"{_percent(parameter.coverage):>11}"
            f"{f'{low:g}..{high:g}':>18}"
        )
    figure.text(
        _X_SCORE_TABLE,
        _Y_SCORE_TABLE,
        "\n".join(rows),
        fontsize=8.5,
        family="monospace",
        va="top",
        linespacing=1.7,
    )
    _rule(figure, _Y_RULE_SCORE)


def _draw_note(figure: Figure, *, deltas: bool, has_comparison: bool) -> None:
    """Write the line that explains what the panels below are showing.

    Args:
        figure: The page.
        deltas: Whether difference curves were asked for.
        has_comparison: Whether a ghost comparison was supplied.
    """
    if deltas and not has_comparison:
        note = (
            "Metrics along the seam. Differences were requested but no ghost package was "
            "given, so the measured values are shown instead."
        )
    elif deltas:
        note = (
            "Differences from the ghost along the seam (§3.1d). Trajectory is the deviation "
            "from the seam axis itself, not a difference; the other three are attempt minus "
            "ghost against a zero line."
        )
    elif has_comparison:
        note = "Metrics along the seam, with the tolerance band and the ghost's own curve."
    else:
        note = "Metrics along the seam, with the tolerance band. No ghost package was given."
    figure.text(_LEFT, _Y_NOTE, note, fontsize=8, va="top", color="#333333", wrap=True)


def _draw_panels(
    figure: Figure,
    *,
    exercise: Exercise,
    gridded: GriddedPass,
    score: AttemptScore,
    comparison: GhostComparison | None,
    show_deltas: bool,
) -> None:
    """Draw the four metric panels over a shared ``s`` axis.

    Args:
        figure: The page.
        exercise: The parsed ``exercise.json``; the only source of the bands.
        gridded: The pass on the grid.
        score: The scores, read for the field each parameter is measured on.
        comparison: The ghost comparison, or ``None``.
        show_deltas: Whether to draw differences rather than measured values.
    """
    centres = gridded.grid.centres_mm
    spec = figure.add_gridspec(
        len(_PANELS),
        1,
        left=0.13,
        right=_RIGHT,
        top=_Y_PANELS_TOP,
        bottom=_Y_PANELS_BOTTOM,
        hspace=0.16,
    )
    axes: list[Axes] = []
    for index, panel in enumerate(_PANELS):
        axis = figure.add_subplot(spec[index, 0], sharex=axes[0] if axes else None)
        axes.append(axis)
        field = score.by_name(panel.parameter).field
        band = parameter_bounds(exercise, panel.parameter)

        if show_deltas and comparison is not None:
            values = getattr(comparison, panel.delta_attr)
            ghost_values = None
            drawn_band = band if panel.banded_in_delta else None
        else:
            values = getattr(gridded, field)
            ghost_values = None if comparison is None else getattr(comparison.ghost, field)
            drawn_band = band

        if drawn_band is not None:
            axis.axhspan(
                drawn_band[0],
                drawn_band[1],
                color=_BAND_COLOUR,
                alpha=0.11,
                linewidth=0.0,
                zorder=0,
                label="tolerance",
            )
        else:
            axis.axhline(0.0, color=_RULE_COLOUR, linewidth=0.9, linestyle="--", zorder=0)

        if ghost_values is not None:
            axis.plot(
                centres,
                ghost_values,
                color=_GHOST_COLOUR,
                linewidth=1.0,
                linestyle="--",
                alpha=0.65,
                zorder=1,
                label="ghost",
            )
        axis.plot(
            centres,
            values,
            color=_ATTEMPT_COLOUR,
            linewidth=1.2,
            zorder=2,
            label="attempt",
        )

        axis.set_ylabel(panel.delta_label if show_deltas else panel.label, fontsize=8.5)
        axis.tick_params(labelsize=7.5)
        axis.grid(True, linewidth=0.4, alpha=0.35)
        axis.margins(x=0.01)
        limits = _limits(values, ghost_values, drawn_band)
        if limits is not None:
            axis.set_ylim(*limits)
        if index < len(_PANELS) - 1:
            axis.tick_params(labelbottom=False)

    # Above the panels rather than inside one of them: a legend box placed in the axes covers
    # the very curve it is explaining, and the trajectory panel is drawn full-height by its
    # tolerance band. It hangs below its anchor so that it cannot collide with the note above,
    # which is free to wrap onto a second line.
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(_RIGHT, _Y_LEGEND),
        ncols=len(handles),
        fontsize=7.5,
        frameon=False,
    )
    axes[-1].set_xlabel("s, mm", fontsize=8.5)
    axes[-1].set_xlim(0.0, gridded.grid.length_mm)


def _limits(
    values: np.ndarray,
    ghost_values: np.ndarray | None,
    band: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Choose the y-range of a panel so that both the curves and the band stay visible.

    Args:
        values: The attempt's curve.
        ghost_values: The reference curve, or ``None``.
        band: The tolerance band, or ``None``.

    Returns:
        The ``(low, high)`` range with a small margin, or ``None`` when there is nothing
        finite to show — an all-``NaN`` parameter with no band — in which case the axes keep
        their own defaults.
    """
    known: list[float] = []
    for array in (values, ghost_values):
        if array is None:
            continue
        # Masked before the min/max rather than handed to np.nanmin, which warns on an
        # all-NaN slice; the suite turns RuntimeWarning into a failure.
        finite = array[np.isfinite(array)]
        if finite.size:
            known.extend((float(finite.min()), float(finite.max())))
    if band is not None:
        known.extend(band)
    if not known:
        return None

    low, high = min(known), max(known)
    # A flat curve inside a band of zero width would otherwise collapse to a single value and
    # leave matplotlib to invent limits of its own.
    margin = (high - low) * _Y_MARGIN or 1.0
    return low - margin, high + margin


def _draw_segments(figure: Figure, segments: tuple[WorstSegment, ...]) -> None:
    """Write the worst stretches of seam.

    Args:
        figure: The page.
        segments: The stretches, longest first.
    """
    _rule(figure, _Y_RULE_SEGMENTS)
    figure.text(
        _LEFT,
        _Y_SEGMENTS_HEADING,
        f"Worst segments (top {len(segments)})" if segments else "Worst segments",
        fontsize=11,
        fontweight="bold",
        va="top",
    )
    if not segments:
        figure.text(
            _LEFT,
            _Y_SEGMENTS,
            "No stretch of the seam was out of tolerance on a weighted parameter.",
            fontsize=9,
            va="top",
        )
        return

    rows = [f"{'#':<3}{'s, mm':>18}{'length, mm':>13}   out of tolerance"]
    for index, segment in enumerate(segments, start=1):
        span = f"{segment.s_from_mm:.1f}..{segment.s_to_mm:.1f}"
        rows.append(
            f"{index:<3}{span:>18}{segment.length_mm:>13.1f}   {', '.join(segment.failing)}"
        )
    figure.text(
        _LEFT,
        _Y_SEGMENTS,
        "\n".join(rows),
        fontsize=8.5,
        family="monospace",
        va="top",
        linespacing=1.7,
    )


def _draw_footer(figure: Figure, gridded: GriddedPass) -> None:
    """Write the line that says what the page was measured on.

    Args:
        figure: The page.
        gridded: The pass on the grid.
    """
    # A grid always has at least one cell, so both ends of it can be read without a guard.
    step = gridded.grid.width_mm[0]
    figure.text(
        _LEFT,
        _Y_FOOTER,
        f"Seam {gridded.grid.length_mm:.3f} mm on a grid of {len(gridded)} cells "
        f"({step:g} mm step, {gridded.grid.width_mm[-1]:.3f} mm tail cell). "
        f"Gaps in a curve are stretches where the value was never measured.",
        fontsize=7.5,
        va="bottom",
        color="#555555",
    )


def _rule(figure: Figure, y: float) -> None:
    """Draw a hairline across the page.

    Args:
        figure: The page.
        y: Height in figure coordinates.
    """
    figure.add_artist(
        Line2D(
            [_LEFT, _RIGHT],
            [y, y],
            color=_RULE_COLOUR,
            linewidth=0.6,
            transform=figure.transFigure,
        )
    )


def _number(value: float, digits: int) -> str:
    """Format a score, which may be unknown.

    Args:
        value: The score.
        digits: Digits after the decimal point.

    Returns:
        The number, or a dash when it is not finite — a parameter with no data at all has no
        score, and printing ``nan`` on a report handed to a student says less than a dash.
    """
    return f"{value:.{digits}f}" if math.isfinite(value) else "—"


def _percent(value: float) -> str:
    """Format a share as a percentage.

    Args:
        value: The share, between 0 and 1.

    Returns:
        The percentage with two decimals, or a dash when it is not finite.
    """
    return f"{value * 100:.2f}%" if math.isfinite(value) else "—"


def _outside(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Flag the cells whose value is known and out of band.

    The twin of :func:`~weldtrainer.domain.scoring._outside_bounds`, over cells rather than
    samples. Compared on the known subset so that a ``NaN`` never reaches the comparison.

    Args:
        values: The per-cell values.
        low: Lower bound, inclusive.
        high: Upper bound, inclusive.

    Returns:
        ``(K,)`` boolean array, ``True`` where the value is finite and out of band.
    """
    known = np.isfinite(values)
    outside = np.zeros(values.shape[0], dtype=np.bool_)
    measured = values[known]
    outside[known] = (measured < low) | (measured > high)
    return outside


def _runs_of_true(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return the half-open index ranges of the consecutive ``True`` runs.

    Args:
        flags: A boolean array.

    Returns:
        One ``(start, stop)`` pair per run, in order along the array.
    """
    if not flags.any():
        return []
    padded = np.concatenate(([False], flags, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(start), int(stop)) for start, stop in zip(changes[::2], changes[1::2])]
