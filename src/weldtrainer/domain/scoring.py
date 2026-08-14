"""Scoring a gridded pass against ``exercise.json`` (assignment §3.1e).

The acceptance criteria (§6) require that editing ``exercise.json`` changes the score without
touching code, so **this module contains no number taken from that file**: not a tolerance,
not a weight, not a default for either. What it does contain is the correspondence between a
scored parameter and the quantity that measures it — ``trajectory`` is ``d_mm``, ``angle`` is
``angle_deg``, ``distance`` is ``dist_mm``, ``speed`` is ``speed_mm_s`` — because without it
the scorer would not know what to measure. Note the asymmetry the config itself has:
``corridor_halfwidth_mm`` is a half-width around zero, while the other three parameters come
as a pair of bounds.

Everything else this layer needs already exists: :mod:`weldtrainer.domain.grid` reduced the
pass to per-cell values and can say, per field, which cells carry one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from weldtrainer.domain.geometry import Seam
from weldtrainer.domain.grid import GriddedPass
from weldtrainer.domain.models import Exercise

SUPPORTED_SCORE_RULE: Final[str] = "share_of_length_in_range"
"""The one ``score_rule`` this module implements (``FORMAT.md`` §7).

A rule name, not a tolerance: it selects an algorithm rather than tuning one. Any other value
is rejected instead of being scored under the only formula we have, because a config that asks
for a different rule and silently receives this one is worse than a config that fails.
"""

_LENGTH_TOLERANCE_MM: Final[float] = 1e-6
"""How far the grid and the exercise polyline may disagree on the seam length.

Not a modelling threshold — a float64 equality margin. The two lengths are the same cumulative
sum computed twice, so they differ only in the last bits; anything larger means the grid was
built over a different seam than the one being scored against.
"""


@dataclass(frozen=True, slots=True)
class _Parameter:
    """One scored parameter: its name in ``weights``, what measures it, and its bounds.

    Attributes:
        name: Key under ``weights`` in ``exercise.json``.
        field: Name of the :class:`~weldtrainer.domain.grid.GriddedPass` array it is read from.
        bounds: Extracts the inclusive ``(lo, hi)`` band from the exercise. A callable rather
            than a pair of stored numbers so that the values are read from the config object
            at scoring time and cannot be captured at import time.
    """

    name: str
    field: str
    bounds: Callable[[Exercise], tuple[float, float]]


def _corridor_bounds(exercise: Exercise) -> tuple[float, float]:
    """Return the trajectory band, which the config states as a half-width around the axis.

    Args:
        exercise: The exercise configuration.

    Returns:
        The inclusive ``(lo, hi)`` band for the signed lateral deviation.
    """
    return -exercise.corridor_halfwidth_mm, exercise.corridor_halfwidth_mm


_PARAMETERS: Final[tuple[_Parameter, ...]] = (
    _Parameter("trajectory", "d_mm", _corridor_bounds),
    _Parameter("angle", "angle_deg", lambda exercise: exercise.angle_range_deg),
    _Parameter("distance", "dist_mm", lambda exercise: exercise.dist_range_mm),
    _Parameter("speed", "speed_mm_s", lambda exercise: exercise.speed_range_mm_s),
)

PARAMETER_NAMES: Final[tuple[str, ...]] = tuple(parameter.name for parameter in _PARAMETERS)
"""The parameters this module knows how to score, in report order."""


@dataclass(frozen=True, slots=True)
class ParameterScore:
    """The score of one parameter, with the lengths it was computed from.

    Attributes:
        name: Key under ``weights`` in ``exercise.json``.
        field: The :class:`~weldtrainer.domain.grid.GriddedPass` field that was measured.
        score: Share of the **covered** length on which the parameter was inside its
            tolerance, between 0 and 1; ``NaN`` when nothing was covered.
        weight: The weight as ``exercise.json`` records it, or ``0.0`` when the config does
            not weight this parameter.
        in_range_mm: Length of the cells that were both covered and in tolerance.
        covered_mm: Length of the cells where the parameter is known.
        seam_length_mm: Total length of the seam.
    """

    name: str
    field: str
    score: float
    weight: float
    in_range_mm: float
    covered_mm: float
    seam_length_mm: float

    @property
    def coverage(self) -> float:
        """Share of the seam length on which this parameter was measured at all."""
        return self.covered_mm / self.seam_length_mm


@dataclass(frozen=True, slots=True)
class AttemptScore:
    """The per-parameter scores of one pass and the integral score built from them.

    Attributes:
        parameters: One entry per known parameter, in :data:`PARAMETER_NAMES` order, whether
            or not the config weights it.
        total: The weighted mean of the finite parameter scores; ``NaN`` when no parameter
            carried both data and weight.
    """

    parameters: tuple[ParameterScore, ...]
    total: float

    def by_name(self, name: str) -> ParameterScore:
        """Return the score of one parameter.

        Args:
            name: One of :data:`PARAMETER_NAMES`.

        Returns:
            That parameter's score.

        Raises:
            ValueError: If no parameter of that name was scored.
        """
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise ValueError(
            f"unknown parameter {name!r}; expected one of {', '.join(PARAMETER_NAMES)}"
        )


def score_pass(gridded: GriddedPass, exercise: Exercise) -> AttemptScore:
    """Score one gridded pass against the exercise configuration (assignment §3.1e).

    The rule is ``FORMAT.md`` §7's ``share_of_length_in_range``: a parameter scores the share
    of the seam length on which it stayed inside its tolerance, and the integral score is the
    weighted mean of those shares. Both the tolerances and the weights are read from
    ``exercise`` on every call, so editing the file changes the score with no code change.

    **The denominator is the covered length, not the whole seam.** A stretch where the sensor
    was down is not a mistake the welder made, so it must not be penalised — but it was not
    demonstrated either, so it must not be credited. It leaves both halves of the fraction,
    and the incompleteness is reported separately as :attr:`ParameterScore.coverage`. This is
    not hypothetical: in ``attempt_02`` the rangefinder and the angle sensor drop out for 71
    consecutive samples, leaving two cells with neither, and the cell crossed during the
    490 ms hole in the stream has no speed. Scoring over the whole seam would cap those
    parameters at 98.9590 % and 99.4795 % however well the pass was welded.

    **Lengths are weighted by cell width, not counted in cells.** The tail cell of the
    supplied exercise is 0.129 mm wide against 1.0 mm for the rest, so counting cells would
    overstate it eightfold.

    **The total is normalised by the weights actually applied**, that is, by the weights of
    the parameters whose score is finite::

        total = sum(w_i * score_i) / sum(w_i)

    Two reasons. The score stays inside ``[0, 1]`` whatever the config weights sum to, and a
    parameter that has no data at all drops out instead of dragging the total down with a
    contribution of zero. On the supplied kit the weights sum to exactly 1.0, so the
    normalisation changes nothing there — which is the point: it costs nothing and removes a
    way for a hand-edited config to produce a nonsensical score.

    Args:
        gridded: The pass reduced onto the seam grid.
        exercise: The parsed ``exercise.json``.

    Returns:
        The per-parameter scores, in :data:`PARAMETER_NAMES` order, and the integral score. A
        parameter the config does not weight is still scored and still reported, with a weight
        of ``0.0``, so the report can show a value the config chose not to count.

    Raises:
        ValueError: If ``score_rule`` is not :data:`SUPPORTED_SCORE_RULE`, if ``weights``
            carries a key this module cannot score, or if the grid and the exercise describe
            seams of different lengths.
    """
    if exercise.score_rule != SUPPORTED_SCORE_RULE:
        raise ValueError(
            f"unsupported score_rule {exercise.score_rule!r}; this build implements only "
            f"{SUPPORTED_SCORE_RULE!r}"
        )

    unknown = sorted(set(exercise.weights) - set(PARAMETER_NAMES))
    if unknown:
        raise ValueError(
            f"exercise.json weights an unknown parameter: {', '.join(repr(k) for k in unknown)}; "
            f"scorable parameters are {', '.join(PARAMETER_NAMES)}"
        )

    seam_length_mm = Seam.from_polyline(exercise.seam_polyline_mm).length_mm
    if abs(gridded.grid.length_mm - seam_length_mm) > _LENGTH_TOLERANCE_MM:
        raise ValueError(
            f"the grid spans {gridded.grid.length_mm:.6f} mm but the exercise seam is "
            f"{seam_length_mm:.6f} mm long; the pass was gridded over a different seam"
        )

    width_mm = gridded.grid.width_mm
    scores = tuple(
        _score_parameter(gridded, exercise, parameter, width_mm) for parameter in _PARAMETERS
    )
    return AttemptScore(parameters=scores, total=_weighted_total(scores))


def _score_parameter(
    gridded: GriddedPass,
    exercise: Exercise,
    parameter: _Parameter,
    width_mm: np.ndarray,
) -> ParameterScore:
    """Score one parameter over the covered part of the seam.

    Args:
        gridded: The pass reduced onto the seam grid.
        exercise: The parsed ``exercise.json``, read for this parameter's bounds and weight.
        parameter: Which parameter to score.
        width_mm: Cell widths of the grid, in millimetres.

    Returns:
        The parameter's score.
    """
    low, high = parameter.bounds(exercise)
    values: np.ndarray = getattr(gridded, parameter.field)
    covered = gridded.covered(parameter.field)

    # Compared on the covered subset rather than over the whole array: a NaN never reaches
    # the comparison, which keeps it out of the "invalid value encountered" warnings the test
    # suite treats as failures.
    known = values[covered]
    in_range = np.zeros_like(covered)
    in_range[covered] = (known >= low) & (known <= high)

    covered_mm = float(width_mm[covered].sum())
    in_range_mm = float(width_mm[in_range].sum())
    return ParameterScore(
        name=parameter.name,
        field=parameter.field,
        score=in_range_mm / covered_mm if covered_mm > 0.0 else math.nan,
        weight=float(exercise.weights.get(parameter.name, 0.0)),
        in_range_mm=in_range_mm,
        covered_mm=covered_mm,
        seam_length_mm=float(width_mm.sum()),
    )


def _weighted_total(scores: tuple[ParameterScore, ...]) -> float:
    """Combine the parameter scores into the integral score.

    Args:
        scores: The per-parameter scores.

    Returns:
        The weighted mean of the finite scores, or ``NaN`` if the weights of the parameters
        that have data add up to zero — there is nothing to average.
    """
    applied = [score for score in scores if math.isfinite(score.score)]
    weight_sum = math.fsum(score.weight for score in applied)
    if weight_sum == 0.0:
        return math.nan
    return math.fsum(score.weight * score.score for score in applied) / weight_sum
