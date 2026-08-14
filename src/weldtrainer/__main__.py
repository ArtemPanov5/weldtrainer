"""Command-line entry point.

This is the only module in the project allowed to print: everything below it reports through
:class:`~weldtrainer.domain.quality.QualityReport` and exceptions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from weldtrainer.domain.loader import (
    DEFAULT_GAP_MULTIPLIER,
    DEFAULT_MAX_INTERPOLATED_SAMPLES,
    ExerciseLoadError,
    PackageLoadError,
    load_exercise,
    load_package,
)

EXIT_OK = 0
EXIT_ISSUES_FOUND = 1
EXIT_LOAD_FAILED = 2


def _build_parser() -> argparse.ArgumentParser:
    """Assemble the command-line parser.

    Returns:
        The parser for ``python -m weldtrainer``.
    """
    parser = argparse.ArgumentParser(
        prog="weldtrainer",
        description="Attempt analysis station for a welding trainer.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser(
        "inspect",
        help="load a recording package and print the loader's quality report",
    )
    inspect.add_argument("package", type=Path, help="package directory (attempt or ghost)")
    inspect.add_argument(
        "--exercise",
        type=Path,
        default=None,
        help="also load an exercise.json and summarise it",
    )
    inspect.add_argument(
        "--gap-multiplier",
        type=float,
        default=DEFAULT_GAP_MULTIPLIER,
        help=(
            "an interval counts as a stream gap above this multiple of the median "
            f"interval (default: {DEFAULT_GAP_MULTIPLIER})"
        ),
    )
    inspect.add_argument(
        "--max-interp",
        type=int,
        default=DEFAULT_MAX_INTERPOLATED_SAMPLES,
        dest="max_interpolated_samples",
        help=(
            "longest run of missing samples to reconstruct, 0 disables interpolation "
            f"(default: {DEFAULT_MAX_INTERPOLATED_SAMPLES})"
        ),
    )
    return parser


def _inspect(args: argparse.Namespace) -> int:
    """Run the ``inspect`` subcommand.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The process exit code.
    """
    try:
        package = load_package(
            args.package,
            gap_multiplier=args.gap_multiplier,
            max_interpolated_samples=args.max_interpolated_samples,
        )
    except PackageLoadError as error:
        print(f"Cannot load package: {error}", file=sys.stderr)
        return EXIT_LOAD_FAILED

    print(package.report.render_text())

    stream = package.stream
    span_ms = int(stream.t_ms[-1] - stream.t_ms[0])
    print()
    print(
        f"{package.meta.attempt_id} ({package.meta.package_type}, "
        f"{package.meta.student_name}): {len(stream)} samples over {span_ms / 1000:.2f} s, "
        f"t={int(stream.t_ms[0])}..{int(stream.t_ms[-1])}"
    )

    if args.exercise is not None:
        try:
            exercise = load_exercise(args.exercise)
        except ExerciseLoadError as error:
            print(f"Cannot load exercise: {error}", file=sys.stderr)
            return EXIT_LOAD_FAILED
        print()
        print(f"Exercise {exercise.exercise_id}: {exercise.title}")
        print(
            f"  seam: {len(exercise.seam_polyline_mm)} polyline points, "
            f"corridor +/-{exercise.corridor_halfwidth_mm:g} mm"
        )
        print(
            f"  tolerances: angle {_span(exercise.angle_range_deg)} deg, "
            f"distance {_span(exercise.dist_range_mm)} mm, "
            f"speed {_span(exercise.speed_range_mm_s)} mm/s"
        )

    return EXIT_ISSUES_FOUND if package.report.has_errors else EXIT_OK


def _span(bounds: tuple[float, float]) -> str:
    """Format a tolerance range for the summary line.

    Args:
        bounds: The ``(lo, hi)`` pair.

    Returns:
        The range as ``lo..hi``.
    """
    lo, hi = bounds
    return f"{lo:g}..{hi:g}"


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` when the package loaded without errors, ``1`` when the report contains errors,
        ``2`` when the package or the exercise could not be loaded at all.
    """
    args = _build_parser().parse_args(argv)
    return _inspect(args)


if __name__ == "__main__":
    raise SystemExit(main())
