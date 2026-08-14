"""Data models for one recording package and for the exercise configuration.

The models mirror the Ghost package format v0.1 (``FORMAT.md`` §3, §4, §7). They only
describe shape and types; every repair decision lives in :mod:`weldtrainer.domain.loader`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from weldtrainer.domain.quality import QualityReport


class PackageMeta(BaseModel):
    """Contents of ``meta.json`` (``FORMAT.md`` §3).

    Unknown keys are kept rather than dropped: the spec requires a parser to tolerate
    fields from future format versions, and the assignment requires the loader to tell the
    operator what it found. ``extra="allow"`` satisfies both — unknown keys land in
    :attr:`model_extra` and the loader reports them as an INFO issue.
    """

    model_config = ConfigDict(extra="allow")

    package_type: str
    """``"attempt"`` or ``"ghost"``. Kept as a plain string, not a ``Literal``: a future
    format version may add package types, and an unexpected value is worth an issue, not a
    crash."""

    attempt_id: str
    student_name: str
    exercise_id: str

    recorded_at: str
    """Left as a string on purpose. The field is informational (it goes into the report
    header), so a malformed timestamp or timezone must not fail the whole load."""

    video_file: str
    video_start_ts_ms: int
    video_resolution: tuple[int, int]
    video_fps: float
    px_per_mm: float

    origin_px: tuple[float, float]
    """Float even though ``FORMAT.md`` says ``[int, int]``: calibration may become
    fractional, and int values widen to float without loss while the reverse would not."""

    source_params: dict[str, Any] = Field(default_factory=dict)


class Exercise(BaseModel):
    """Contents of ``exercise.json`` (``FORMAT.md`` §7).

    Nothing here is normalised or defaulted. The acceptance criteria require that editing
    this file changes the score without touching code, so the model hands back exactly what
    the file says; interpreting weights and ranges is the scoring layer's job.
    """

    model_config = ConfigDict(extra="allow")

    exercise_id: str
    title: str
    seam_polyline_mm: list[tuple[float, float]]
    corridor_halfwidth_mm: float
    angle_range_deg: tuple[float, float]
    dist_range_mm: tuple[float, float]
    speed_range_mm_s: tuple[float, float]
    weights: dict[str, float]
    score_rule: str

    @field_validator("seam_polyline_mm")
    @classmethod
    def _polyline_has_a_segment(
        cls, value: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Reject a polyline that cannot define a seam.

        Args:
            value: The parsed polyline.

        Returns:
            The polyline unchanged.

        Raises:
            ValueError: If fewer than two points were given.
        """
        if len(value) < 2:
            raise ValueError(f"seam_polyline_mm needs at least 2 points, got {len(value)}")
        return value

    @field_validator("corridor_halfwidth_mm")
    @classmethod
    def _corridor_is_positive(cls, value: float) -> float:
        """Reject a non-positive tolerance corridor.

        Args:
            value: The parsed half-width, in millimetres.

        Returns:
            The half-width unchanged.

        Raises:
            ValueError: If the half-width is zero or negative.
        """
        if value <= 0:
            raise ValueError(f"corridor_halfwidth_mm must be positive, got {value}")
        return value

    @field_validator("angle_range_deg", "dist_range_mm", "speed_range_mm_s")
    @classmethod
    def _range_is_ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        """Reject a tolerance range whose bounds are equal or swapped.

        Args:
            value: The parsed ``(lo, hi)`` pair.

        Returns:
            The pair unchanged.

        Raises:
            ValueError: If ``lo`` is not strictly below ``hi``.
        """
        lo, hi = value
        if lo >= hi:
            raise ValueError(f"range bounds must satisfy lo < hi, got [{lo}, {hi}]")
        return value


@dataclass(frozen=True, slots=True)
class MetricsStream:
    """The metrics of one package as parallel arrays.

    Structure-of-arrays rather than a list of records because every consumer downstream is
    a vector operation (projection onto the seam polyline, resampling onto an ``s`` grid,
    differences against the Ghost, plots), and because the player needs a fast lookup of the
    sample nearest a video frame — that is ``np.searchsorted`` over :attr:`t_ms`.

    Attributes:
        t_ms: ``int64``, strictly increasing unix milliseconds. Integer because the spec
            defines time as an integer and because float64 arithmetic on values near 1.8e12
            starts shedding low-order digits.
        x_px: ``float64`` pixel coordinates; ``NaN`` where the sample was unusable.
        y_px: ``float64`` pixel coordinates; ``NaN`` where the sample was unusable.
        angle_deg: ``float64`` electrode angle, ``NaN`` where missing or unreadable.
        dist_mm: ``float64`` rangefinder distance, ``NaN`` where missing or unreadable.
        valid: ``bool`` flag as recorded by the source, passed through untouched.
    """

    t_ms: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray
    angle_deg: np.ndarray
    dist_mm: np.ndarray
    valid: np.ndarray

    def __len__(self) -> int:
        """Return the number of samples in the stream."""
        return int(self.t_ms.shape[0])

    def __post_init__(self) -> None:
        """Check that the arrays line up and carry the expected dtypes.

        Raises:
            ValueError: If an array is not one-dimensional, lengths differ, or a dtype is
                not the one documented for that field.
        """
        expected: tuple[tuple[str, np.dtype], ...] = (
            ("t_ms", np.dtype(np.int64)),
            ("x_px", np.dtype(np.float64)),
            ("y_px", np.dtype(np.float64)),
            ("angle_deg", np.dtype(np.float64)),
            ("dist_mm", np.dtype(np.float64)),
            ("valid", np.dtype(np.bool_)),
        )
        length = int(self.t_ms.shape[0]) if self.t_ms.ndim == 1 else -1
        for name, dtype in expected:
            array: np.ndarray = getattr(self, name)
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-dimensional, got shape {array.shape}")
            if array.shape[0] != length:
                raise ValueError(
                    f"{name} has length {array.shape[0]}, expected {length} to match t_ms"
                )
            if array.dtype != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {array.dtype}")


@dataclass(frozen=True, slots=True)
class LoadedPackage:
    """A package after loading: metadata, the repaired stream, and what was wrong with it."""

    path: Path
    meta: PackageMeta
    stream: MetricsStream
    report: QualityReport
