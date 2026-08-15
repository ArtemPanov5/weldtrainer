"""Command-line entry point.

This is the only module in the project allowed to print: everything below it reports through
:class:`~weldtrainer.domain.quality.QualityReport` and exceptions.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

from weldtrainer.domain.geometry import Calibration, Seam, project_to_seam
from weldtrainer.domain.grid import GriddedPass, SeamGrid, compare_to_ghost, grid_pass
from weldtrainer.domain.loader import (
    DEFAULT_GAP_MULTIPLIER,
    DEFAULT_MAX_INTERPOLATED_SAMPLES,
    ExerciseLoadError,
    PackageLoadError,
    load_exercise,
    load_package,
)
from weldtrainer.domain.models import Exercise, LoadedPackage
from weldtrainer.domain.scoring import AttemptScore, score_pass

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

    play = subparsers.add_parser(
        "play",
        help="open the playback window on a recording package",
    )
    play.add_argument("package", type=Path, help="package directory (attempt or ghost)")
    play.add_argument(
        "--exercise",
        type=Path,
        default=None,
        help=(
            "exercise.json; without it the player still plays the video, but the seam "
            "values (s, d, speed) have no seam to be measured against"
        ),
    )
    play.add_argument(
        "--ghost",
        type=Path,
        default=None,
        help=(
            "reference package (package_type=ghost); its trajectory is re-projected "
            "through table millimetres and drawn over the attempt's own frame"
        ),
    )

    report = subparsers.add_parser(
        "report",
        help="write the one-page report of a pass",
    )
    report.add_argument("package", type=Path, help="package directory (attempt or ghost)")
    report.add_argument(
        "--exercise",
        type=Path,
        required=True,
        help="exercise.json; required, because without it there is nothing to score against",
    )
    report.add_argument(
        "--ghost",
        type=Path,
        default=None,
        help="reference package; its curves are drawn next to the attempt's own",
    )
    report.add_argument(
        "--deltas",
        action="store_true",
        help=(
            "plot the differences from the ghost (assignment §3.1d) instead of the measured "
            "values; ignored without --ghost"
        ),
    )
    report.add_argument(
        "--out",
        type=Path,
        required=True,
        help="file to write; the suffix picks the format (.pdf or .png)",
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

        try:
            score = score_pass(_grid(package, exercise), exercise)
        except ValueError as error:
            print(f"Cannot score the pass: {error}", file=sys.stderr)
            return EXIT_LOAD_FAILED
        print()
        _print_score(score, exercise)

    return EXIT_ISSUES_FOUND if package.report.has_errors else EXIT_OK


def _grid(package: LoadedPackage, exercise: Exercise) -> GriddedPass:
    """Project a loaded pass onto the exercise's seam and reduce it onto the 1 mm grid.

    Args:
        package: The loaded package.
        exercise: The parsed ``exercise.json``.

    Returns:
        The pass on the grid, ready to be scored or plotted.
    """
    seam = Seam.from_polyline(exercise.seam_polyline_mm)
    x_mm, y_mm = Calibration.from_meta(package.meta).to_mm(
        package.stream.x_px, package.stream.y_px
    )
    projection = project_to_seam(x_mm, y_mm, seam)
    return grid_pass(projection, package.stream, SeamGrid.over(seam))


def _print_score(score: AttemptScore, exercise: Exercise) -> None:
    """Print the per-parameter breakdown and the integral score (assignment §3.1e).

    Every number shown is derived from ``exercise.json``, which is what makes this block the
    one-command demonstration of the acceptance criterion in §6: edit the file, run the
    command again, watch the numbers move.

    Args:
        score: The scores of the pass.
        exercise: The parsed ``exercise.json``, read for the name of the rule.
    """
    print(f"Score ({exercise.score_rule})")
    for parameter in score.parameters:
        print(
            f"  {parameter.name:<12} {_score_number(parameter.score)}   "
            f"weight {parameter.weight:.2f}   "
            f"coverage {parameter.coverage * 100:6.2f}%"
        )
    print("  ---")
    print(f"  {'total':<12} {_score_number(score.total)}")


def _score_number(value: float) -> str:
    """Format one score for the console.

    Args:
        value: The score, possibly ``NaN`` when the parameter had no data at all.

    Returns:
        The score to six decimals, or a dash of the same width when it is unknown.
    """
    return f"{value:.6f}" if math.isfinite(value) else f"{'-':<8}"


def _play(args: argparse.Namespace) -> int:
    """Run the ``play`` subcommand.

    The Qt import happens here rather than at module level so that ``inspect`` keeps working
    on a machine without PySide6.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The process exit code.
    """
    try:
        package = load_package(args.package)
    except PackageLoadError as error:
        print(f"Cannot load package: {error}", file=sys.stderr)
        return EXIT_LOAD_FAILED

    video = package.path / package.meta.video_file
    if not video.is_file():
        print(
            f"The package has no video to play: {video} is missing. "
            f"meta.json names it as video_file; run 'inspect' for the full report.",
            file=sys.stderr,
        )
        return EXIT_LOAD_FAILED

    exercise = None
    if args.exercise is not None:
        try:
            exercise = load_exercise(args.exercise)
        except ExerciseLoadError as error:
            print(f"Cannot load exercise: {error}", file=sys.stderr)
            return EXIT_LOAD_FAILED

    ghost = None
    if args.ghost is not None:
        try:
            ghost = load_package(args.ghost)
        except PackageLoadError as error:
            print(f"Cannot load ghost package: {error}", file=sys.stderr)
            return EXIT_LOAD_FAILED

    # FFmpeg dumps the whole container description — format, duration, codec, resolution — at
    # its INFO level every time it opens a file, and Qt announces its multimedia backend on top
    # of that: a dozen lines that read like a failure and are not. Only the informational level
    # is silenced, so a video that genuinely fails to open still says so, both on stderr and in
    # the window's status bar. ``setdefault`` rather than an assignment: an operator who set the
    # variable themselves is asking for those diagnostics and gets to keep them. It has to
    # happen before Qt is imported, because the rules are read when its logging first runs.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*.info=false")

    try:
        from weldtrainer.ui.player import run_player
    except ImportError as error:
        print(
            f"The player needs PySide6, which is not importable: {error}. "
            f"Install the project's dependencies (pip install -e .) and try again.",
            file=sys.stderr,
        )
        return EXIT_LOAD_FAILED

    issues = len(package.report.issues)
    print(
        f"Playing {package.meta.attempt_id} ({package.meta.package_type}, "
        f"{package.meta.student_name}): {len(package.stream)} samples, "
        f"{issues} issue(s) found by the loader"
        + ("" if exercise is None else f", exercise {exercise.exercise_id}")
    )
    if exercise is None:
        print("No --exercise given: the seam, the corridor and s/d/speed stay out of the window.")
    if ghost is not None:
        print(
            f"Ghost {ghost.meta.attempt_id} ({ghost.meta.student_name}): "
            f"{len(ghost.stream)} samples, {len(ghost.report.issues)} issue(s) found by "
            f"the loader"
        )
        # Not an error: the geometry still converts, and the operator may have meant it. But
        # a reference recorded for another exercise says nothing about this pass, so it is
        # said once here and again in the window's status bar.
        if ghost.meta.exercise_id != package.meta.exercise_id:
            print(
                f"Warning: the ghost was recorded for exercise {ghost.meta.exercise_id!r} "
                f"and this pass for {package.meta.exercise_id!r}; comparing them is "
                f"meaningless.",
                file=sys.stderr,
            )
    return run_player(package, exercise, ghost=ghost)


def _report(args: argparse.Namespace) -> int:
    """Run the ``report`` subcommand.

    matplotlib is imported here rather than at module level so that ``inspect`` and ``play``
    keep working — and keep starting quickly — on a machine that does not have it.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The process exit code.
    """
    try:
        package = load_package(args.package)
    except PackageLoadError as error:
        print(f"Cannot load package: {error}", file=sys.stderr)
        return EXIT_LOAD_FAILED

    try:
        exercise = load_exercise(args.exercise)
    except ExerciseLoadError as error:
        print(f"Cannot load exercise: {error}", file=sys.stderr)
        return EXIT_LOAD_FAILED

    ghost = None
    if args.ghost is not None:
        try:
            ghost = load_package(args.ghost)
        except PackageLoadError as error:
            print(f"Cannot load ghost package: {error}", file=sys.stderr)
            return EXIT_LOAD_FAILED
        # The same warning the player prints, for the same reason: the arithmetic still works,
        # but a reference recorded for another exercise says nothing about this pass.
        if ghost.meta.exercise_id != package.meta.exercise_id:
            print(
                f"Warning: the ghost was recorded for exercise {ghost.meta.exercise_id!r} "
                f"and this pass for {package.meta.exercise_id!r}; comparing them is "
                f"meaningless.",
                file=sys.stderr,
            )

    try:
        from weldtrainer.domain.report import render_report, worst_segments
    except ImportError as error:
        print(
            f"The report needs matplotlib, which is not importable: {error}. "
            f"Install the project's dependencies (pip install -e .) and try again.",
            file=sys.stderr,
        )
        return EXIT_LOAD_FAILED

    gridded = _grid(package, exercise)
    comparison = None if ghost is None else compare_to_ghost(gridded, _grid(ghost, exercise))
    if args.deltas and comparison is None:
        print(
            "Warning: --deltas needs a reference to take differences from; without --ghost "
            "the report shows the measured values instead.",
            file=sys.stderr,
        )

    try:
        score = score_pass(gridded, exercise)
        segments = worst_segments(gridded, exercise)
        render_report(
            args.out,
            package=package,
            exercise=exercise,
            gridded=gridded,
            score=score,
            comparison=comparison,
            deltas=args.deltas,
        )
    except (OSError, ValueError) as error:
        print(f"Cannot write the report: {error}", file=sys.stderr)
        return EXIT_LOAD_FAILED

    print(
        f"{args.out}: total {_score_number(score.total)}, "
        f"{len(segments)} worst segment(s)"
    )
    return EXIT_OK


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
        For ``inspect``: ``0`` when the package loaded without errors, ``1`` when the report
        contains errors, ``2`` when the package or the exercise could not be loaded at all or
        the pass could not be scored.
        For ``play``: the exit code of the Qt application, or ``2`` when the package, the
        exercise, the ghost package, the video file or PySide6 itself is missing.
        For ``report``: ``0`` when the page was written, ``2`` when the package, the exercise
        or the reference could not be loaded, or when the page could not be produced.
    """
    args = _build_parser().parse_args(argv)
    handlers = {"inspect": _inspect, "play": _play, "report": _report}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
