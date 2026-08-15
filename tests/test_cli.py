"""The command line itself, on synthetic packages: what it prints and what it returns.

The point of these tests is the two surfaces the acceptance criteria are demonstrated on. The
score block of ``inspect`` is how §6 — "editing ``exercise.json`` changes the score without
touching code" — is checked in one command; the exit codes of ``report`` are how a failure to
produce the page is told apart from a page that was produced.

The kit's own numbers live in ``test_cli_kit.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from weldtrainer.__main__ import EXIT_LOAD_FAILED, EXIT_OK, main

PackageBuilder = Callable[..., Path]

SEAM = [(0.0, 0.0), (20.0, 0.0)]

T0_MS = 1_000_000
"""Time base of the synthetic streams; any integer will do, this one matches the fixture meta."""

SAMPLES_PER_MM = 50
"""50 samples per millimetre at 10 ms each is a travel speed of exactly 2 mm/s."""

PX_PER_MM = 4.0
ORIGIN_PX = 100.0

EXERCISE: dict[str, Any] = {
    "exercise_id": "ex-line-01",
    "title": "Straight seam, test fixture",
    "seam_polyline_mm": SEAM,
    "corridor_halfwidth_mm": 1.0,
    "angle_range_deg": [70.0, 85.0],
    "dist_range_mm": [2.0, 5.0],
    "speed_range_mm_s": [1.5, 4.0],
    "weights": {"trajectory": 0.4, "angle": 0.3, "distance": 0.2, "speed": 0.1},
    "score_rule": "share_of_length_in_range",
}


@pytest.fixture
def exercise_file(tmp_path: Path) -> Path:
    """Write the fixture exercise to disk.

    Returns:
        The path of the written ``exercise.json``.
    """
    return write_exercise(tmp_path / "exercise.json")


def write_exercise(path: Path, **overrides: Any) -> Path:
    """Write the fixture exercise, optionally with fields replaced.

    Args:
        path: Where to write it.
        **overrides: Fields to replace.

    Returns:
        The path it was written to.
    """
    path.write_text(json.dumps({**EXERCISE, **overrides}), encoding="utf-8")
    return path


@pytest.fixture
def package(make_package: PackageBuilder) -> Path:
    """Build a clean pass that runs the fixture seam end to end at 2 mm/s.

    The stream is laid out in pixels, so it goes through the same calibration the real
    packages do: ``px_per_mm`` is 4 and the origin is at (100, 100).

    Returns:
        The package directory.
    """
    return make_package(records())


def run(*argv: str) -> int:
    """Run the command line with the given arguments.

    Args:
        *argv: The arguments, without the program name.

    Returns:
        The exit code.
    """
    return main(list(argv))


# --- inspect --------------------------------------------------------------------------------


def test_inspect_without_an_exercise_prints_no_score(
    package: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("inspect", str(package)) == EXIT_OK

    assert "Score" not in capsys.readouterr().out


def test_inspect_with_an_exercise_prints_every_parameter(
    package: Path, exercise_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run("inspect", str(package), "--exercise", str(exercise_file)) == EXIT_OK

    out = capsys.readouterr().out
    assert "Score (share_of_length_in_range)" in out
    for name in ("trajectory", "angle", "distance", "speed"):
        assert name in out
    assert "total        1.000000" in out


def test_inspect_prints_the_weight_and_the_coverage_of_a_parameter(
    package: Path, exercise_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run("inspect", str(package), "--exercise", str(exercise_file))

    out = capsys.readouterr().out
    assert "trajectory   1.000000   weight 0.40   coverage 100.00%" in out


def test_inspect_follows_an_edited_config_without_a_code_change(
    package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The §6 acceptance criterion as the reviewer will run it: same command, same code, an
    # edited file, different numbers on the screen.
    strict = write_exercise(tmp_path / "strict.json", angle_range_deg=[80.0, 85.0])

    run("inspect", str(package), "--exercise", str(strict))

    out = capsys.readouterr().out
    assert "angle        0.000000" in out
    assert "total        0.700000" in out


def test_inspect_rejects_an_unscorable_rule(
    package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = write_exercise(tmp_path / "other.json", score_rule="mean_absolute_error")

    assert run("inspect", str(package), "--exercise", str(other)) == EXIT_LOAD_FAILED
    assert "Cannot score the pass" in capsys.readouterr().err


def test_inspect_reports_a_parameter_with_no_data_as_a_dash(
    make_package: PackageBuilder, exercise_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = make_package(records(angle_deg=None))

    run("inspect", str(package), "--exercise", str(exercise_file))

    out = capsys.readouterr().out
    assert re.search(r"angle\s+-\s+weight 0\.30\s+coverage\s+0\.00%", out)
    assert "nan" not in out


# --- report ---------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".pdf", ".png"])
def test_report_writes_the_page(
    package: Path,
    exercise_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    suffix: str,
) -> None:
    out_path = tmp_path / f"report{suffix}"

    assert run(
        "report", str(package), "--exercise", str(exercise_file), "--out", str(out_path)
    ) == EXIT_OK

    assert out_path.stat().st_size > 0
    out = capsys.readouterr().out
    assert str(out_path) in out
    assert "total 1.000000" in out
    assert "0 worst segment(s)" in out


def test_report_counts_the_worst_segments_it_found(
    package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    strict = write_exercise(tmp_path / "strict.json", angle_range_deg=[80.0, 85.0])

    run("report", str(package), "--exercise", str(strict), "--out", str(tmp_path / "r.pdf"))

    assert "1 worst segment(s)" in capsys.readouterr().out


def test_report_accepts_a_ghost(
    package: Path,
    make_package: PackageBuilder,
    exercise_file: Path,
    tmp_path: Path,
) -> None:
    ghost = make_package(records(angle_deg=78.0), name="ghost", meta_overrides={
        "package_type": "ghost", "attempt_id": "g-test-0001"
    })
    out_path = tmp_path / "report.pdf"

    assert run(
        "report",
        str(package),
        "--exercise",
        str(exercise_file),
        "--ghost",
        str(ghost),
        "--deltas",
        "--out",
        str(out_path),
    ) == EXIT_OK

    assert out_path.stat().st_size > 0


def test_report_warns_when_deltas_have_no_reference(
    package: Path, exercise_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(
        "report",
        str(package),
        "--exercise",
        str(exercise_file),
        "--deltas",
        "--out",
        str(tmp_path / "report.pdf"),
    ) == EXIT_OK

    assert "--deltas needs a reference" in capsys.readouterr().err


def test_report_warns_when_the_ghost_belongs_to_another_exercise(
    package: Path,
    make_package: PackageBuilder,
    exercise_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ghost = make_package(
        records(),
        name="ghost",
        meta_overrides={"package_type": "ghost", "exercise_id": "ex-other-99"},
    )

    assert run(
        "report",
        str(package),
        "--exercise",
        str(exercise_file),
        "--ghost",
        str(ghost),
        "--out",
        str(tmp_path / "report.pdf"),
    ) == EXIT_OK

    assert "recorded for exercise 'ex-other-99'" in capsys.readouterr().err


def test_report_fails_on_a_missing_package(
    exercise_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(
        "report",
        str(tmp_path / "nowhere"),
        "--exercise",
        str(exercise_file),
        "--out",
        str(tmp_path / "report.pdf"),
    ) == EXIT_LOAD_FAILED

    assert "Cannot load package" in capsys.readouterr().err


def test_report_fails_on_a_missing_exercise(
    package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(
        "report",
        str(package),
        "--exercise",
        str(tmp_path / "nowhere.json"),
        "--out",
        str(tmp_path / "report.pdf"),
    ) == EXIT_LOAD_FAILED

    assert "Cannot load exercise" in capsys.readouterr().err


def test_report_fails_on_a_missing_ghost(
    package: Path, exercise_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(
        "report",
        str(package),
        "--exercise",
        str(exercise_file),
        "--ghost",
        str(tmp_path / "nowhere"),
        "--out",
        str(tmp_path / "report.pdf"),
    ) == EXIT_LOAD_FAILED

    assert "Cannot load ghost package" in capsys.readouterr().err


def test_report_fails_on_an_unwritable_output(
    package: Path, exercise_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(
        "report",
        str(package),
        "--exercise",
        str(exercise_file),
        "--out",
        str(tmp_path / "missing" / "report.pdf"),
    ) == EXIT_LOAD_FAILED

    assert "Cannot write the report" in capsys.readouterr().err


def test_report_needs_an_exercise(package: Path, tmp_path: Path) -> None:
    # Not a load failure but an argument error: there is nothing to score against, so the
    # command cannot even be formed.
    with pytest.raises(SystemExit) as error:
        run("report", str(package), "--out", str(tmp_path / "report.pdf"))

    assert error.value.code == 2


def test_report_needs_an_output_path(package: Path, exercise_file: Path) -> None:
    with pytest.raises(SystemExit) as error:
        run("report", str(package), "--exercise", str(exercise_file))

    assert error.value.code == 2


def records(*, angle_deg: float | None = 75.0) -> list[dict[str, Any]]:
    """Build the records of a clean pass along the fixture seam.

    Args:
        angle_deg: The electrode angle every sample carries; ``None`` records a pass whose
            angle sensor never reported at all.

    Returns:
        The records, ready for the package builder.
    """
    length_mm = SEAM[-1][0]
    count = int(length_mm * SAMPLES_PER_MM) + 1
    return [
        {
            "t_ms": T0_MS + index * 10,
            "x_px": ORIGIN_PX + index * PX_PER_MM / SAMPLES_PER_MM,
            "y_px": ORIGIN_PX,
            "angle_deg": angle_deg,
            "dist_mm": 3.0,
            "valid": True,
        }
        for index in range(count)
    ]
