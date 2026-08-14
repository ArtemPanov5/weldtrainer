"""Structures describing what a loader found wrong with a recording package.

The loader never raises on defective data it can describe: it records an :class:`Issue`
instead and keeps going. A :class:`QualityReport` collects those issues and renders the
human-readable summary required by the assignment (§3.1a).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class Severity(StrEnum):
    """How badly a finding affects the usability of the data."""

    INFO = "info"
    """Behaviour explicitly allowed by the format spec; no data was lost."""

    WARNING = "warning"
    """A deviation that was handled by a documented repair rule."""

    ERROR = "error"
    """Data was lost or is unusable as recorded."""


class IssueCode(StrEnum):
    """Stable machine-readable identifiers for every kind of finding."""

    # reading the file
    LINE_UNPARSEABLE = "line_unparseable"
    LINE_NOT_OBJECT = "line_not_object"
    RECORD_DROPPED_NO_TIME = "record_dropped_no_time"
    # record structure
    UNKNOWN_FIELD_IN_RECORD = "unknown_field_in_record"
    UNKNOWN_FIELD_IN_META = "unknown_field_in_meta"
    MISSING_FIELD_IN_RECORD = "missing_field_in_record"
    BAD_TYPE = "bad_type"
    UNEXPECTED_PACKAGE_TYPE = "unexpected_package_type"
    NULL_IN_REQUIRED_FIELD = "null_in_required_field"
    NULL_IN_OPTIONAL_FIELD = "null_in_optional_field"
    # time
    TIME_NOT_MONOTONIC = "time_not_monotonic"
    TIME_DUPLICATE = "time_duplicate"
    TIME_BEFORE_VIDEO_START = "time_before_video_start"
    STREAM_GAP = "stream_gap"
    # values
    COORD_OUT_OF_FRAME = "coord_out_of_frame"
    ANGLE_FOLDED = "angle_folded"
    ANGLE_UNREADABLE = "angle_unreadable"
    DISTANCE_NEGATIVE = "distance_negative"
    MEASUREMENT_INVALID_FLAG = "measurement_invalid_flag"
    # repair
    SHORT_GAP_INTERPOLATED = "short_gap_interpolated"
    # package
    VIDEO_FILE_MISSING = "video_file_missing"


@dataclass(frozen=True, slots=True)
class Issue:
    """One aggregated finding.

    An issue describes a *kind* of problem across the whole stream, not a single record:
    71 records with ``valid=false`` produce one issue with ``count=71``, not 71 issues.
    The only exception is :attr:`IssueCode.STREAM_GAP`, where each gap gets its own issue
    because gaps are few and the position of each one matters.
    """

    code: IssueCode
    severity: Severity
    count: int
    """How many records or samples are affected."""

    detail: str
    """Human-readable specifics: what exactly was found and what was done about it."""

    first_t_ms: int | None = None
    last_t_ms: int | None = None
    sample_lines: tuple[int, ...] = ()
    """Up to five 1-based source line numbers, as examples."""


_SEVERITY_ORDER: tuple[Severity, ...] = (Severity.ERROR, Severity.WARNING, Severity.INFO)


@dataclass(slots=True)
class QualityReport:
    """Everything the loader noticed while reading one package."""

    source: Path
    lines_read: int = 0
    records_parsed: int = 0
    records_kept: int = 0
    issues: list[Issue] = field(default_factory=list)

    def add(self, issue: Issue) -> None:
        """Append a finding to the report.

        Args:
            issue: The finding to record.
        """
        self.issues.append(issue)

    @property
    def has_errors(self) -> bool:
        """Whether any finding is of severity :attr:`Severity.ERROR`."""
        return any(issue.severity is Severity.ERROR for issue in self.issues)

    def by_severity(self, severity: Severity) -> list[Issue]:
        """Return the findings of one severity, in the order they were recorded.

        Args:
            severity: Severity to filter by.

        Returns:
            The matching issues; an empty list if there are none.
        """
        return [issue for issue in self.issues if issue.severity is severity]

    def render_text(self) -> str:
        """Render the report as a human-readable block.

        Findings are grouped by severity, most severe first. Works on an empty report.

        Returns:
            A multi-line string without a trailing newline.
        """
        lines = [
            f"Package: {self.source}",
            f"Lines read: {self.lines_read}    parsed: {self.records_parsed}"
            f"    kept: {self.records_kept}",
        ]
        if not self.issues:
            lines.append("")
            lines.append("No issues found.")
            return "\n".join(lines)

        for severity in _SEVERITY_ORDER:
            group = self.by_severity(severity)
            if not group:
                continue
            lines.append("")
            lines.append(f"{severity.upper()} ({len(group)})")
            for issue in group:
                lines.append(f"  [{issue.code}] {issue.count}: {issue.detail}")
                context = _render_context(issue)
                if context:
                    lines.append(f"      {context}")
        return "\n".join(lines)


def _render_context(issue: Issue) -> str:
    """Build the secondary line of an issue: time span and example line numbers.

    Args:
        issue: The finding to describe.

    Returns:
        The context string, or an empty string when there is nothing to show.
    """
    parts: list[str] = []
    if issue.first_t_ms is not None and issue.last_t_ms is not None:
        if issue.first_t_ms == issue.last_t_ms:
            parts.append(f"t={issue.first_t_ms}")
        else:
            parts.append(f"t={issue.first_t_ms}..{issue.last_t_ms}")
    elif issue.first_t_ms is not None:
        parts.append(f"t={issue.first_t_ms}")
    if issue.sample_lines:
        listed = ", ".join(str(number) for number in issue.sample_lines)
        parts.append(f"lines {listed}")
    return "  ".join(parts)
