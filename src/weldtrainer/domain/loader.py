"""Reading, validating and repairing recording packages.

The loader turns a package directory into a :class:`~weldtrainer.domain.models.LoadedPackage`:
metadata, a metrics stream that downstream code can use without further checks, and a
:class:`~weldtrainer.domain.quality.QualityReport` describing everything that was wrong with
the recording.

Defective data is never fatal. An exception is raised only when the package cannot be
represented at all (see :class:`PackageLoadError`); anything the loader can describe and
repair becomes an issue in the report instead.

The loader deliberately knows nothing about ``exercise.json`` tolerances. ``angle_range_deg``,
``dist_range_mm`` and ``speed_range_mm_s`` describe *bad welding*, not *broken data*; mixing
the two would mean a change of the exercise config silently changes what counts as a defect.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import ValidationError

from weldtrainer.domain.models import Exercise, LoadedPackage, MetricsStream, PackageMeta
from weldtrainer.domain.quality import Issue, IssueCode, QualityReport, Severity

DEFAULT_GAP_MULTIPLIER: Final[float] = 3.0
"""How many median sample intervals an interval must exceed to count as a stream gap."""

DEFAULT_MAX_INTERPOLATED_SAMPLES: Final[int] = 3
"""Longest run of missing samples that is reconstructed by linear interpolation."""

_META_FILENAME: Final[str] = "meta.json"
_METRICS_FILENAME: Final[str] = "metrics.jsonl"
_KNOWN_PACKAGE_TYPES: Final[frozenset[str]] = frozenset({"attempt", "ghost"})
_KNOWN_RECORD_FIELDS: Final[frozenset[str]] = frozenset(
    {"t_ms", "x_px", "y_px", "angle_deg", "dist_mm", "valid"}
)
_MAX_SAMPLE_LINES: Final[int] = 5

# The angle is defined as the angle between the electrode axis and the workpiece plane, which
# by definition lives in [0, 90]. Readings in (90, 180] are folded back (see _check_angle);
# outside [0, 180] a reading has no interpretation under any convention.
_ANGLE_VERTICAL_DEG: Final[float] = 90.0
_ANGLE_MAX_READABLE_DEG: Final[float] = 180.0

# Numeric fields that carry NaN for "no usable value" and can be interpolated.
_INTERPOLATED_FIELDS: Final[tuple[str, ...]] = ("x_px", "y_px", "angle_deg", "dist_mm")

_TallyFn = Callable[[IssueCode, str | None, int, int | None], None]
"""Callback used by the per-field readers to record one occurrence of an issue."""


class PackageLoadError(Exception):
    """A recording package cannot be represented at all.

    Raised when the directory or ``meta.json`` is missing or unreadable, when a field the
    rest of the application depends on is absent, when ``metrics.jsonl`` is missing, or when
    no usable record survives parsing. The message is meant to be shown to a person in a
    dialog, so it carries no traceback jargon.
    """


class ExerciseLoadError(Exception):
    """An exercise configuration file is missing, unreadable or invalid."""


@dataclass(slots=True)
class _Tally:
    """Running aggregate for one kind of per-record finding."""

    count: int = 0
    first_t_ms: int | None = None
    last_t_ms: int | None = None
    lines: list[int] = field(default_factory=list)

    def note(self, line_no: int, t_ms: int | None) -> None:
        """Record one occurrence.

        Args:
            line_no: 1-based line number in the source file.
            t_ms: Timestamp of the record, or ``None`` if it has no usable one.
        """
        self.count += 1
        if len(self.lines) < _MAX_SAMPLE_LINES:
            self.lines.append(line_no)
        if t_ms is None:
            return
        if self.first_t_ms is None or t_ms < self.first_t_ms:
            self.first_t_ms = t_ms
        if self.last_t_ms is None or t_ms > self.last_t_ms:
            self.last_t_ms = t_ms


@dataclass(slots=True)
class _RawRecords:
    """Records accepted by the line-by-line reader, still in file order."""

    t_ms: list[int] = field(default_factory=list)
    x_px: list[float] = field(default_factory=list)
    y_px: list[float] = field(default_factory=list)
    angle_deg: list[float] = field(default_factory=list)
    dist_mm: list[float] = field(default_factory=list)
    valid: list[bool] = field(default_factory=list)
    line_no: list[int] = field(default_factory=list)


def load_package(
    path: str | Path,
    *,
    gap_multiplier: float = DEFAULT_GAP_MULTIPLIER,
    max_interpolated_samples: int = DEFAULT_MAX_INTERPOLATED_SAMPLES,
) -> LoadedPackage:
    """Load one recording package (attempt or ghost) and report its defects.

    The stream returned is already repaired: samples are sorted by time, unusable values are
    NaN, angles follow the spec's convention, and short holes are interpolated. Everything
    that was changed is described in the report.

    Args:
        path: Package directory containing ``meta.json``, ``metrics.jsonl`` and the video.
        gap_multiplier: An interval between consecutive samples counts as a stream gap once
            it exceeds this multiple of the stream's *median* interval. The median is used
            rather than the nominal 100 Hz of the spec so that the check adapts to the
            package at hand instead of hard-coding a rate. The value 3.0 is not tuned to the
            supplied kit: intervals there are strictly bimodal (10 ms or 490 ms), so any
            multiplier between 1.5 and 48 gives the same answer.
        max_interpolated_samples: Longest run of consecutive missing samples that is filled
            in by linear interpolation between its finite neighbours. The justification is
            physical: at ~10 ms per sample the electrode moves about 0.03 mm, so restoring
            one or two points between known neighbours reconstructs rather than invents. The
            kit does not constrain this threshold either — its defects are either 1 sample
            long or 48/71 samples long, with nothing in between. Set to 0 to disable
            interpolation entirely.

    Returns:
        The parsed metadata, the repaired metrics stream, and the quality report.

    Raises:
        PackageLoadError: If the package cannot be represented at all: no directory, no or
            unreadable ``meta.json``, a missing field the application depends on, no
            ``metrics.jsonl``, or no usable record left after parsing.
    """
    package_dir = Path(path)
    if not package_dir.is_dir():
        raise PackageLoadError(f"Package directory not found: {package_dir}")

    report = QualityReport(source=package_dir)

    # 1. Metadata.
    meta = _load_meta(package_dir / _META_FILENAME)
    _report_meta_findings(meta, report)

    # 2. Video file: its absence only disables the player, not the analysis.
    if not (package_dir / meta.video_file).is_file():
        report.add(
            Issue(
                code=IssueCode.VIDEO_FILE_MISSING,
                severity=Severity.WARNING,
                count=1,
                detail=(
                    f"{meta.video_file!r} is not in the package; metrics analysis still "
                    f"works, playback does not"
                ),
            )
        )

    # 3-4. Read and parse the metrics stream.
    raw = _read_metrics(package_dir / _METRICS_FILENAME, report)
    if not raw.t_ms:
        raise PackageLoadError(
            f"No usable metric records in {package_dir / _METRICS_FILENAME}: "
            f"{report.lines_read} line(s) read, none of them yielded a record with a "
            f"timestamp"
        )

    t_ms = np.asarray(raw.t_ms, dtype=np.int64)
    x_px = np.asarray(raw.x_px, dtype=np.float64)
    y_px = np.asarray(raw.y_px, dtype=np.float64)
    angle_deg = np.asarray(raw.angle_deg, dtype=np.float64)
    dist_mm = np.asarray(raw.dist_mm, dtype=np.float64)
    valid = np.asarray(raw.valid, dtype=np.bool_)
    src_line = np.asarray(raw.line_no, dtype=np.int64)

    # 5. Restore chronological order.
    order = _check_monotonic_and_sort(t_ms, src_line, report)
    t_ms, x_px, y_px = t_ms[order], x_px[order], y_px[order]
    angle_deg, dist_mm, valid = angle_deg[order], dist_mm[order], valid[order]
    src_line = src_line[order]

    # 6-10. Value checks. Order matters: the repairs below turn bad samples into NaN, and
    # step 11 must run afterwards so that interpolation sees those holes.
    _check_duplicate_times(t_ms, src_line, report)
    _check_coords_in_frame(x_px, y_px, t_ms, src_line, meta.video_resolution, report)
    _check_angle(angle_deg, t_ms, src_line, report)
    _check_distance(dist_mm, t_ms, src_line, report)
    _report_invalid_flag(valid, t_ms, src_line, report)
    _check_stream_gaps(t_ms, gap_multiplier, report)

    # 11. Repair short holes, now that every check has marked what it rejected.
    arrays: dict[str, np.ndarray] = {
        "x_px": x_px,
        "y_px": y_px,
        "angle_deg": angle_deg,
        "dist_mm": dist_mm,
    }
    for name in _INTERPOLATED_FIELDS:
        _interpolate_short_gaps(
            name, arrays[name], t_ms, src_line, max_interpolated_samples, report
        )

    # 12. Consistency with the video clock (FORMAT.md §6: one shared scale per package).
    if int(t_ms[0]) < meta.video_start_ts_ms:
        report.add(
            Issue(
                code=IssueCode.TIME_BEFORE_VIDEO_START,
                severity=Severity.WARNING,
                count=1,
                detail=(
                    f"metrics start {meta.video_start_ts_ms - int(t_ms[0])} ms before the "
                    f"first video frame ({meta.video_start_ts_ms})"
                ),
                first_t_ms=int(t_ms[0]),
            )
        )

    stream = MetricsStream(
        t_ms=t_ms,
        x_px=x_px,
        y_px=y_px,
        angle_deg=angle_deg,
        dist_mm=dist_mm,
        valid=valid,
    )
    report.records_kept = len(stream)
    return LoadedPackage(path=package_dir, meta=meta, stream=stream, report=report)


def load_exercise(path: str | Path) -> Exercise:
    """Load an exercise configuration.

    No quality report is produced here: unlike a recording, a config file is either correct
    or the work cannot proceed.

    Args:
        path: Path to ``exercise.json``.

    Returns:
        The parsed exercise, exactly as written in the file — nothing normalised, nothing
        defaulted.

    Raises:
        ExerciseLoadError: If the file is missing, is not valid JSON, or fails validation.
    """
    exercise_path = Path(path)
    try:
        payload = json.loads(exercise_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ExerciseLoadError(f"Exercise file not found: {exercise_path}") from None
    except OSError as error:
        raise ExerciseLoadError(f"Cannot read {exercise_path}: {error.strerror}") from None
    except json.JSONDecodeError as error:
        raise ExerciseLoadError(
            f"{exercise_path} is not valid JSON: {error.msg} (line {error.lineno})"
        ) from None

    try:
        return Exercise.model_validate(payload)
    except ValidationError as error:
        raise ExerciseLoadError(
            f"{exercise_path} is not a valid exercise: {_describe_validation_error(error)}"
        ) from None


def _load_meta(meta_path: Path) -> PackageMeta:
    """Read and validate ``meta.json``.

    Args:
        meta_path: Path to the metadata file.

    Returns:
        The parsed metadata.

    Raises:
        PackageLoadError: If the file is missing, unreadable, not valid JSON, or lacks a
            field the application depends on.
    """
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PackageLoadError(f"Package metadata not found: {meta_path}") from None
    except OSError as error:
        raise PackageLoadError(f"Cannot read {meta_path}: {error.strerror}") from None
    except json.JSONDecodeError as error:
        raise PackageLoadError(
            f"{meta_path} is not valid JSON: {error.msg} (line {error.lineno})"
        ) from None

    try:
        return PackageMeta.model_validate(payload)
    except ValidationError as error:
        raise PackageLoadError(
            f"{meta_path} is not usable package metadata: {_describe_validation_error(error)}"
        ) from None


def _describe_validation_error(error: ValidationError) -> str:
    """Turn a pydantic error into a sentence a person can act on.

    Args:
        error: The validation error raised by pydantic.

    Returns:
        A semicolon-separated list of ``field: problem`` items.
    """
    parts = []
    for item in error.errors():
        location = ".".join(str(step) for step in item["loc"]) or "<root>"
        parts.append(f"{location}: {item['msg']}")
    return "; ".join(parts)


def _report_meta_findings(meta: PackageMeta, report: QualityReport) -> None:
    """Report metadata observations that are not fatal.

    Args:
        meta: The parsed metadata.
        report: Report to append to.
    """
    extra = meta.model_extra or {}
    if extra:
        names = ", ".join(sorted(extra))
        report.add(
            Issue(
                code=IssueCode.UNKNOWN_FIELD_IN_META,
                severity=Severity.INFO,
                count=len(extra),
                detail=f"field(s) not in format v0.1, kept as-is: {names}",
            )
        )
    if meta.package_type not in _KNOWN_PACKAGE_TYPES:
        report.add(
            Issue(
                code=IssueCode.UNEXPECTED_PACKAGE_TYPE,
                severity=Severity.WARNING,
                count=1,
                detail=(
                    f"package_type={meta.package_type!r} is neither 'attempt' nor 'ghost'; "
                    f"the package is loaded anyway"
                ),
            )
        )


def _read_metrics(metrics_path: Path, report: QualityReport) -> _RawRecords:
    """Parse ``metrics.jsonl`` line by line, reporting everything malformed.

    Args:
        metrics_path: Path to the metrics file.
        report: Report to append to; its line and record counters are filled in here.

    Returns:
        The accepted records, still in file order.

    Raises:
        PackageLoadError: If the file is missing or unreadable.
    """
    try:
        text = metrics_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise PackageLoadError(f"Metrics stream not found: {metrics_path}") from None
    except OSError as error:
        raise PackageLoadError(f"Cannot read {metrics_path}: {error.strerror}") from None

    raw = _RawRecords()
    tallies: dict[tuple[IssueCode, str | None], _Tally] = {}
    unknown_names: set[str] = set()

    def tally(code: IssueCode, field_name: str | None, line_no: int, t_ms: int | None) -> None:
        tallies.setdefault((code, field_name), _Tally()).note(line_no, t_ms)

    lines_read = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        lines_read = line_no
        if not line.strip():
            continue  # blank separators are not a defect
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            tally(IssueCode.LINE_UNPARSEABLE, None, line_no, None)
            continue
        if not isinstance(record, dict):
            tally(IssueCode.LINE_NOT_OBJECT, None, line_no, None)
            continue

        report.records_parsed += 1

        t_ms = _as_int(record.get("t_ms"))
        if t_ms is None:
            tally(IssueCode.RECORD_DROPPED_NO_TIME, None, line_no, None)
            continue

        unknown = set(record) - _KNOWN_RECORD_FIELDS
        if unknown:
            unknown_names |= unknown
            tally(IssueCode.UNKNOWN_FIELD_IN_RECORD, None, line_no, t_ms)

        raw.t_ms.append(t_ms)
        raw.line_no.append(line_no)
        raw.x_px.append(_read_required_number(record, "x_px", line_no, t_ms, tally))
        raw.y_px.append(_read_required_number(record, "y_px", line_no, t_ms, tally))
        raw.angle_deg.append(_read_optional_number(record, "angle_deg", line_no, t_ms, tally))
        raw.dist_mm.append(_read_optional_number(record, "dist_mm", line_no, t_ms, tally))
        raw.valid.append(_read_flag(record, "valid", line_no, t_ms, tally))

    report.lines_read = lines_read
    _flush_tallies(tallies, unknown_names, report)
    return raw


def _as_int(value: object) -> int | None:
    """Coerce a JSON value to an integer timestamp.

    ``bool`` is a subclass of ``int`` in Python, so it is rejected explicitly.

    Args:
        value: The raw JSON value.

    Returns:
        The integer value, or ``None`` if the value is not a finite number.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return int(value)
    return None


def _as_float(value: object) -> float | None:
    """Coerce a JSON value to a float measurement.

    ``bool`` is a subclass of ``int`` in Python, so ``{"x_px": true}`` must not quietly
    become ``1.0``; it is rejected explicitly.

    Args:
        value: The raw JSON value.

    Returns:
        The float value, or ``None`` if the value is not a number.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _read_required_number(
    record: dict[str, Any],
    name: str,
    line_no: int,
    t_ms: int,
    tally: _TallyFn,
) -> float:
    """Read a field the spec marks as a non-nullable number.

    Args:
        record: The parsed JSON object.
        name: Field name.
        line_no: 1-based source line number.
        t_ms: Timestamp of the record.
        tally: Callback recording one occurrence of an issue.

    Returns:
        The value, or ``NaN`` if it is absent, null or not a number.
    """
    if record.get(name) is None:
        tally(IssueCode.NULL_IN_REQUIRED_FIELD, name, line_no, t_ms)
        return float("nan")
    value = _as_float(record[name])
    if value is None:
        tally(IssueCode.BAD_TYPE, name, line_no, t_ms)
        return float("nan")
    return value


def _read_optional_number(
    record: dict[str, Any],
    name: str,
    line_no: int,
    t_ms: int,
    tally: _TallyFn,
) -> float:
    """Read a field the spec marks as ``number | null``.

    Args:
        record: The parsed JSON object.
        name: Field name.
        line_no: 1-based source line number.
        t_ms: Timestamp of the record.
        tally: Callback recording one occurrence of an issue.

    Returns:
        The value, or ``NaN`` if it is absent, null or not a number.
    """
    if record.get(name) is None:
        tally(IssueCode.NULL_IN_OPTIONAL_FIELD, name, line_no, t_ms)
        return float("nan")
    value = _as_float(record[name])
    if value is None:
        tally(IssueCode.BAD_TYPE, name, line_no, t_ms)
        return float("nan")
    return value


def _read_flag(
    record: dict[str, Any],
    name: str,
    line_no: int,
    t_ms: int,
    tally: _TallyFn,
) -> bool:
    """Read the boolean confidence flag.

    Args:
        record: The parsed JSON object.
        name: Field name.
        line_no: 1-based source line number.
        t_ms: Timestamp of the record.
        tally: Callback recording one occurrence of an issue.

    Returns:
        The flag, defaulting to ``False`` when absent or of the wrong type.
    """
    if name not in record:
        tally(IssueCode.MISSING_FIELD_IN_RECORD, name, line_no, t_ms)
        return False
    value = record[name]
    if not isinstance(value, bool):
        tally(IssueCode.BAD_TYPE, name, line_no, t_ms)
        return False
    return value


_TALLY_TEMPLATES: Final[dict[IssueCode, tuple[Severity, str]]] = {
    IssueCode.LINE_UNPARSEABLE: (Severity.ERROR, "line(s) are not valid JSON, skipped"),
    IssueCode.LINE_NOT_OBJECT: (
        Severity.ERROR,
        "line(s) are valid JSON but not an object, skipped",
    ),
    IssueCode.RECORD_DROPPED_NO_TIME: (
        Severity.ERROR,
        "record(s) without a usable t_ms, dropped (a sample with no time cannot be placed)",
    ),
    IssueCode.UNKNOWN_FIELD_IN_RECORD: (
        Severity.INFO,
        "record(s) carry field(s) not in format v0.1",
    ),
    IssueCode.NULL_IN_REQUIRED_FIELD: (
        Severity.ERROR,
        "sample(s) where the spec forbids null, set to NaN",
    ),
    IssueCode.NULL_IN_OPTIONAL_FIELD: (Severity.INFO, "sample(s) are null, allowed by the spec"),
    IssueCode.BAD_TYPE: (Severity.ERROR, "sample(s) are not of the type the spec requires"),
    IssueCode.MISSING_FIELD_IN_RECORD: (Severity.WARNING, "record(s) omit the field"),
}


def _flush_tallies(
    tallies: dict[tuple[IssueCode, str | None], _Tally],
    unknown_names: set[str],
    report: QualityReport,
) -> None:
    """Turn the per-record accumulators into aggregated issues.

    Args:
        tallies: Accumulators keyed by issue code and field name.
        unknown_names: Every unknown field name seen across records.
        report: Report to append to.
    """
    for (code, name), accumulated in tallies.items():
        severity, template = _TALLY_TEMPLATES[code]
        if code is IssueCode.BAD_TYPE and name == "valid":
            # A malformed flag costs nothing: the measurement itself is still there.
            severity = Severity.WARNING
        if code is IssueCode.UNKNOWN_FIELD_IN_RECORD:
            detail = f"{template}: {', '.join(sorted(unknown_names))}"
        elif name is None:
            detail = template
        elif code is IssueCode.MISSING_FIELD_IN_RECORD:
            detail = f"{name}: {template}, treated as false"
        elif code is IssueCode.BAD_TYPE and name == "valid":
            detail = f"{name}: {template}, treated as false"
        elif code is IssueCode.BAD_TYPE:
            detail = f"{name}: {template}, set to NaN"
        else:
            detail = f"{name}: {template}"
        report.add(
            Issue(
                code=code,
                severity=severity,
                count=accumulated.count,
                detail=detail,
                first_t_ms=accumulated.first_t_ms,
                last_t_ms=accumulated.last_t_ms,
                sample_lines=tuple(accumulated.lines),
            )
        )


def _check_monotonic_and_sort(
    t_ms: np.ndarray, src_line: np.ndarray, report: QualityReport
) -> np.ndarray:
    """Count backward time steps and return the permutation that sorts the stream.

    Records are reordered rather than dropped. A backward step means the transport
    reshuffled records in flight; ``t_ms`` was stamped by the source at measurement time and
    stays correct, so sorting restores the original order instead of inventing one, whereas
    dropping would throw away perfectly healthy samples.

    Args:
        t_ms: Timestamps in file order.
        src_line: Source line numbers in file order.
        report: Report to append to.

    Returns:
        A stable ``argsort`` permutation over ``t_ms``.
    """
    if t_ms.size > 1:
        steps = np.diff(t_ms)
        backward = np.flatnonzero(steps < 0)
        if backward.size:
            involved = np.union1d(backward, backward + 1)
            report.add(
                Issue(
                    code=IssueCode.TIME_NOT_MONOTONIC,
                    severity=Severity.WARNING,
                    count=int(backward.size),
                    detail=(
                        f"time steps backwards, max rollback {int(-steps[backward].min())} ms; "
                        f"records reordered by timestamp, none dropped"
                    ),
                    first_t_ms=int(t_ms[involved].min()),
                    last_t_ms=int(t_ms[involved].max()),
                    sample_lines=_sample_lines(src_line[involved]),
                )
            )
    # kind="stable" is required: the default quicksort would shuffle equal timestamps
    # arbitrarily, making the loaded stream differ between runs on the same file.
    return np.argsort(t_ms, kind="stable")


def _check_duplicate_times(
    t_ms: np.ndarray, src_line: np.ndarray, report: QualityReport
) -> None:
    """Report samples sharing a timestamp with their predecessor.

    Duplicates are kept: two measurements stamped alike are still two measurements, and
    which of them to prefer is not the loader's call.

    Args:
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        report: Report to append to.
    """
    if t_ms.size < 2:
        return
    duplicated = np.flatnonzero(np.diff(t_ms) == 0) + 1
    if not duplicated.size:
        return
    report.add(
        Issue(
            code=IssueCode.TIME_DUPLICATE,
            severity=Severity.WARNING,
            count=int(duplicated.size),
            detail="sample(s) repeat the previous timestamp, kept as recorded",
            first_t_ms=int(t_ms[duplicated].min()),
            last_t_ms=int(t_ms[duplicated].max()),
            sample_lines=_sample_lines(src_line[duplicated]),
        )
    )


def _check_coords_in_frame(
    x_px: np.ndarray,
    y_px: np.ndarray,
    t_ms: np.ndarray,
    src_line: np.ndarray,
    resolution: tuple[int, int],
    report: QualityReport,
) -> None:
    """Reject electrode coordinates that fall outside the video frame.

    The bounds come from the documents, not from taste: ``FORMAT.md`` §4 defines ``x_px`` and
    ``y_px`` as pixel coordinates *of the ``video.mp4`` frame*, whose size is
    ``meta.video_resolution``. Both coordinates are dropped together — a point with a corrupt
    ``x`` is not a usable point.

    Args:
        x_px: Horizontal coordinates, modified in place.
        y_px: Vertical coordinates, modified in place.
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        resolution: ``(width, height)`` of the video frame, in pixels.
        report: Report to append to.
    """
    width, height = resolution
    outside = (np.isfinite(x_px) & ((x_px < 0) | (x_px >= width))) | (
        np.isfinite(y_px) & ((y_px < 0) | (y_px >= height))
    )
    hits = np.flatnonzero(outside)
    if not hits.size:
        return
    x_px[outside] = np.nan
    y_px[outside] = np.nan
    report.add(
        Issue(
            code=IssueCode.COORD_OUT_OF_FRAME,
            severity=Severity.ERROR,
            count=int(hits.size),
            detail=f"sample(s) outside the {width}x{height} frame, both coordinates set to NaN",
            first_t_ms=int(t_ms[hits].min()),
            last_t_ms=int(t_ms[hits].max()),
            sample_lines=_sample_lines(src_line[hits]),
        )
    )


def _check_angle(
    angle_deg: np.ndarray, t_ms: np.ndarray, src_line: np.ndarray, report: QualityReport
) -> None:
    """Bring electrode angles into the range the spec defines, folding rather than clipping.

    ``FORMAT.md`` §4 defines the angle as the one between the electrode axis and the
    workpiece plane, which by definition lies in [0, 90]. A reading in (90, 180] means the
    electrode passed the vertical, and the corresponding geometric angle is ``180 - θ``;
    folding restores the spec's convention. Clipping to 90 instead would assert "exactly
    vertical", which is physically wrong and would create an artificial plateau in the data.
    Outside [0, 180] the reading has no interpretation under any convention and is dropped.

    The maximum overshoot goes into the issue detail so that a harmless 0.8° excursion past
    the vertical is distinguishable from a sensor that is broken by 60°, without the loader
    having to invent a "broken sensor" threshold.

    Args:
        angle_deg: Angles in degrees, modified in place.
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        report: Report to append to.
    """
    finite = np.isfinite(angle_deg)
    unreadable = finite & ((angle_deg < 0) | (angle_deg > _ANGLE_MAX_READABLE_DEG))
    hits = np.flatnonzero(unreadable)
    if hits.size:
        angle_deg[unreadable] = np.nan
        report.add(
            Issue(
                code=IssueCode.ANGLE_UNREADABLE,
                severity=Severity.ERROR,
                count=int(hits.size),
                detail=(
                    f"sample(s) outside [0, {_ANGLE_MAX_READABLE_DEG:g}] degrees, "
                    f"uninterpretable, set to NaN"
                ),
                first_t_ms=int(t_ms[hits].min()),
                last_t_ms=int(t_ms[hits].max()),
                sample_lines=_sample_lines(src_line[hits]),
            )
        )

    folded = np.isfinite(angle_deg) & (angle_deg > _ANGLE_VERTICAL_DEG)
    hits = np.flatnonzero(folded)
    if not hits.size:
        return
    overshoot = float(angle_deg[folded].max() - _ANGLE_VERTICAL_DEG)
    angle_deg[folded] = _ANGLE_MAX_READABLE_DEG - angle_deg[folded]
    report.add(
        Issue(
            code=IssueCode.ANGLE_FOLDED,
            severity=Severity.WARNING,
            count=int(hits.size),
            detail=(
                f"sample(s) past the vertical, max overshoot {overshoot:.1f} deg; "
                f"folded to 180-theta per the spec's definition of the angle"
            ),
            first_t_ms=int(t_ms[hits].min()),
            last_t_ms=int(t_ms[hits].max()),
            sample_lines=_sample_lines(src_line[hits]),
        )
    )


def _check_distance(
    dist_mm: np.ndarray, t_ms: np.ndarray, src_line: np.ndarray, report: QualityReport
) -> None:
    """Reject negative rangefinder readings.

    Only the lower bound is checked. It follows from the definition — a distance to the
    workpiece cannot be negative. No upper bound is imposed: none follows from the documents
    (unlike the angle, whose limit follows from its definition), and the kit offers no
    empirical footing either, topping out at 6.79 mm with no outliers at all.

    Args:
        dist_mm: Distances in millimetres, modified in place.
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        report: Report to append to.
    """
    negative = np.isfinite(dist_mm) & (dist_mm < 0)
    hits = np.flatnonzero(negative)
    if not hits.size:
        return
    dist_mm[negative] = np.nan
    report.add(
        Issue(
            code=IssueCode.DISTANCE_NEGATIVE,
            severity=Severity.ERROR,
            count=int(hits.size),
            detail="sample(s) with a negative distance to the workpiece, set to NaN",
            first_t_ms=int(t_ms[hits].min()),
            last_t_ms=int(t_ms[hits].max()),
            sample_lines=_sample_lines(src_line[hits]),
        )
    )


def _report_invalid_flag(
    valid: np.ndarray, t_ms: np.ndarray, src_line: np.ndarray, report: QualityReport
) -> None:
    """Report samples the source marked as unreliable, without touching their values.

    ``FORMAT.md`` §4 says fields *may* be null when ``valid=false`` — may, not will. In the
    kit, a run of 71 flagged samples still carries smooth, neighbour-consistent ``x_px`` and
    ``y_px`` while only ``angle_deg`` and ``dist_mm`` are null: the camera kept tracking the
    electrode, the rangefinder and the angle sensor dropped out. Blanking coordinates on the
    flag would punch a 700 ms hole into an otherwise intact trajectory. The corruption in
    this format is per-field, and an explicit null is more precise than a coarse flag, so the
    flag is passed through and consumers decide for themselves.

    Args:
        valid: Confidence flags.
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        report: Report to append to.
    """
    hits = np.flatnonzero(~valid)
    if not hits.size:
        return
    runs = 1 + int(np.count_nonzero(np.diff(hits) > 1))
    report.add(
        Issue(
            code=IssueCode.MEASUREMENT_INVALID_FLAG,
            severity=Severity.INFO,
            count=int(hits.size),
            detail=(
                f"sample(s) flagged valid=false in {runs} run(s); values kept as recorded, "
                f"the flag is passed through to consumers"
            ),
            first_t_ms=int(t_ms[hits].min()),
            last_t_ms=int(t_ms[hits].max()),
            sample_lines=_sample_lines(src_line[hits]),
        )
    )


def _check_stream_gaps(t_ms: np.ndarray, gap_multiplier: float, report: QualityReport) -> None:
    """Report holes in the sample stream, one issue per hole.

    Gaps get an issue each rather than one aggregate: there are few of them and the position
    of each one matters to whoever reviews the attempt.

    Args:
        t_ms: Sorted timestamps.
        gap_multiplier: Multiple of the median interval above which an interval is a gap.
        report: Report to append to.
    """
    if t_ms.size < 2:
        return
    steps = np.diff(t_ms)
    median = float(np.median(steps))
    if median <= 0:
        # Every timestamp is duplicated; there is no cadence to compare against, and the
        # duplicates are already reported on their own.
        return
    for index in np.flatnonzero(steps > gap_multiplier * median):
        duration = int(steps[index])
        missing = max(int(round(duration / median)) - 1, 1)
        report.add(
            Issue(
                code=IssueCode.STREAM_GAP,
                severity=Severity.ERROR,
                count=1,
                detail=(
                    f"gap of {duration} ms (~{missing} sample(s) missing at the stream's "
                    f"median cadence of {median:g} ms)"
                ),
                first_t_ms=int(t_ms[index]),
                last_t_ms=int(t_ms[index + 1]),
            )
        )


def _interpolate_short_gaps(
    name: str,
    values: np.ndarray,
    t_ms: np.ndarray,
    src_line: np.ndarray,
    max_interpolated_samples: int,
    report: QualityReport,
) -> None:
    """Fill short runs of missing values by linear interpolation over time.

    Runs at either end of the array are never filled: with a neighbour on one side only that
    would be extrapolation, which invents data rather than restoring it.

    Args:
        name: Field name, for the issue detail.
        values: The field's samples, modified in place.
        t_ms: Sorted timestamps.
        src_line: Source line numbers, sorted alongside.
        max_interpolated_samples: Longest run to fill; ``0`` disables the repair.
        report: Report to append to.
    """
    if max_interpolated_samples <= 0 or values.size == 0:
        return
    missing = ~np.isfinite(values)
    if not missing.any():
        return

    edges = np.flatnonzero(np.diff(np.concatenate(([0], missing.view(np.int8), [0]))))
    starts, stops = edges[0::2], edges[1::2]
    filled: list[int] = []
    for start, stop in zip(starts, stops):
        if start == 0 or stop == values.size:
            continue  # no neighbour on one side: extrapolation, not interpolation
        if stop - start > max_interpolated_samples:
            continue
        before, after = int(start) - 1, int(stop)
        span = float(t_ms[after] - t_ms[before])
        if span > 0:
            fraction = (t_ms[start:stop] - t_ms[before]) / span
        else:
            # Duplicated timestamps around the hole leave no time base; fall back to even
            # spacing by index so the fill stays finite.
            fraction = (np.arange(start, stop) - before) / float(after - before)
        values[start:stop] = values[before] + (values[after] - values[before]) * fraction
        filled.extend(range(int(start), int(stop)))

    if not filled:
        return
    index = np.asarray(filled, dtype=np.int64)
    report.add(
        Issue(
            code=IssueCode.SHORT_GAP_INTERPOLATED,
            severity=Severity.WARNING,
            count=int(index.size),
            detail=(
                f"{name}: missing sample(s) reconstructed by linear interpolation between "
                f"finite neighbours (runs of at most {max_interpolated_samples})"
            ),
            first_t_ms=int(t_ms[index].min()),
            last_t_ms=int(t_ms[index].max()),
            sample_lines=_sample_lines(src_line[index]),
        )
    )


def _sample_lines(lines: np.ndarray) -> tuple[int, ...]:
    """Take up to five source line numbers as examples for an issue.

    Args:
        lines: Line numbers of the affected records.

    Returns:
        At most five line numbers, in ascending order.
    """
    return tuple(int(value) for value in np.sort(lines)[:_MAX_SAMPLE_LINES])
