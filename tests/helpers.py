"""Small assertions shared by the loader tests."""

from __future__ import annotations

from weldtrainer.domain.quality import Issue, IssueCode, QualityReport


def issues_of(report: QualityReport, code: IssueCode) -> list[Issue]:
    """Return every issue carrying the given code.

    Args:
        report: The report to search.
        code: The code to look for.

    Returns:
        The matching issues, in the order the loader recorded them.
    """
    return [issue for issue in report.issues if issue.code is code]


def one_issue(report: QualityReport, code: IssueCode) -> Issue:
    """Return the single issue carrying the given code.

    Args:
        report: The report to search.
        code: The code to look for.

    Returns:
        The one matching issue.

    Raises:
        AssertionError: If there is not exactly one match.
    """
    found = issues_of(report, code)
    assert len(found) == 1, f"expected exactly one {code}, got {len(found)}: {found}"
    return found[0]


def codes(report: QualityReport) -> set[IssueCode]:
    """Return the set of issue codes present in a report.

    Args:
        report: The report to inspect.

    Returns:
        Every code that appears at least once.
    """
    return {issue.code for issue in report.issues}
