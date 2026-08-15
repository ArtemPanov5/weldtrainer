"""The command line on the complete data kit, which ships outside the repository.

This is where the score block of ``inspect`` is pinned to the measured numbers, and where the
acceptance criterion of §6 is checked the way a reviewer would check it: run the command, edit
``exercise.json``, run it again, read the difference off the screen. The configuration is
edited through a copy written into ``tmp_path`` — the kit itself is never touched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from weldtrainer.__main__ import EXIT_LOAD_FAILED, EXIT_OK, main

SCORES = [
    ("ghost_01", 1.000000, 1.000000, 1.000000, 0.963542, 0.992708),
    ("attempt_01", 0.984386, 0.911518, 1.000000, 0.811953, 0.935586),
    ("attempt_02", 1.000000, 0.984221, 1.000000, 0.795273, 0.955110),
]

COVERAGE = [
    ("ghost_01", 99.93, 99.93, 99.93, 99.93),
    ("attempt_01", 100.00, 100.00, 100.00, 100.00),
    ("attempt_02", 100.00, 98.96, 98.96, 99.48),
]

MINIMUM_PAGE_BYTES = 10 * 1024


def score_of(out: str, parameter: str) -> float:
    """Read one score out of what ``inspect`` printed.

    Args:
        out: The captured standard output.
        parameter: The parameter name, or ``total``.

    Returns:
        The score as printed.

    Raises:
        AssertionError: If the parameter does not appear in the output.
    """
    match = re.search(rf"^\s+{parameter}\s+([\d.]+)", out, re.MULTILINE)
    assert match is not None, f"no {parameter!r} line in:\n{out}"
    return float(match.group(1))


def coverage_of(out: str, parameter: str) -> float:
    """Read one coverage percentage out of what ``inspect`` printed.

    Args:
        out: The captured standard output.
        parameter: The parameter name.

    Returns:
        The coverage in percent, as printed.

    Raises:
        AssertionError: If the parameter does not appear in the output.
    """
    match = re.search(rf"^\s+{parameter}\s+.*coverage\s+([\d.]+)%", out, re.MULTILINE)
    assert match is not None, f"no {parameter!r} coverage in:\n{out}"
    return float(match.group(1))


@pytest.mark.parametrize(
    ("name", "trajectory", "angle", "distance", "speed", "total"), SCORES
)
def test_inspect_prints_the_measured_scores(
    kit_dir: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    trajectory: float,
    angle: float,
    distance: float,
    speed: float,
    total: float,
) -> None:
    code = main(
        ["inspect", str(kit_dir / name), "--exercise", str(kit_dir / "exercise.json")]
    )

    out = capsys.readouterr().out
    # Not EXIT_OK across the board: attempt_02 carries loader errors and exits 1. The score is
    # still printed, which is the point — a defect in the data does not withhold the marking.
    assert code != EXIT_LOAD_FAILED
    assert score_of(out, "trajectory") == pytest.approx(trajectory, abs=1e-6)
    assert score_of(out, "angle") == pytest.approx(angle, abs=1e-6)
    assert score_of(out, "distance") == pytest.approx(distance, abs=1e-6)
    assert score_of(out, "speed") == pytest.approx(speed, abs=1e-6)
    assert score_of(out, "total") == pytest.approx(total, abs=1e-6)


@pytest.mark.parametrize(("name", "trajectory", "angle", "distance", "speed"), COVERAGE)
def test_inspect_prints_the_measured_coverage(
    kit_dir: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    trajectory: float,
    angle: float,
    distance: float,
    speed: float,
) -> None:
    main(["inspect", str(kit_dir / name), "--exercise", str(kit_dir / "exercise.json")])

    out = capsys.readouterr().out
    assert coverage_of(out, "trajectory") == pytest.approx(trajectory, abs=5e-3)
    assert coverage_of(out, "angle") == pytest.approx(angle, abs=5e-3)
    assert coverage_of(out, "distance") == pytest.approx(distance, abs=5e-3)
    assert coverage_of(out, "speed") == pytest.approx(speed, abs=5e-3)


def test_inspect_prints_the_weights_of_the_kit(
    kit_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        ["inspect", str(kit_dir / "attempt_01"), "--exercise", str(kit_dir / "exercise.json")]
    )

    out = capsys.readouterr().out
    assert "weight 0.30" in out  # trajectory
    assert "weight 0.25" in out  # angle and distance
    assert "weight 0.20" in out  # speed


def test_inspect_without_an_exercise_prints_no_score(
    kit_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["inspect", str(kit_dir / "attempt_01")])

    assert "Score" not in capsys.readouterr().out


def test_an_edited_config_changes_what_inspect_prints(
    kit_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The §6 criterion, run the way it will be demonstrated: one file edited, one command
    # repeated, no code touched in between.
    config = json.loads((kit_dir / "exercise.json").read_text(encoding="utf-8"))
    config["weights"] = {"trajectory": 0.3, "angle": 0.25, "distance": 0.25, "speed": 0.8}
    edited = tmp_path / "exercise.json"
    edited.write_text(json.dumps(config), encoding="utf-8")

    main(["inspect", str(kit_dir / "attempt_01"), "--exercise", str(kit_dir / "exercise.json")])
    before = score_of(capsys.readouterr().out, "total")
    main(["inspect", str(kit_dir / "attempt_01"), "--exercise", str(edited)])
    after = capsys.readouterr().out

    assert before == pytest.approx(0.935586, abs=1e-6)
    assert score_of(after, "total") == pytest.approx(0.889224, abs=1e-6)
    assert "weight 0.80" in after


def test_report_writes_a_page_for_attempt_01_against_the_ghost(
    kit_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "attempt_01.pdf"

    code = main(
        [
            "report",
            str(kit_dir / "attempt_01"),
            "--exercise",
            str(kit_dir / "exercise.json"),
            "--ghost",
            str(kit_dir / "ghost_01"),
            "--out",
            str(path),
        ]
    )

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert path.stat().st_size > MINIMUM_PAGE_BYTES
    assert str(path) in out
    assert "total 0.935586" in out
    assert "3 worst segment(s)" in out


def test_report_writes_a_delta_page_for_attempt_02(kit_dir: Path, tmp_path: Path) -> None:
    path = tmp_path / "attempt_02.png"

    code = main(
        [
            "report",
            str(kit_dir / "attempt_02"),
            "--exercise",
            str(kit_dir / "exercise.json"),
            "--ghost",
            str(kit_dir / "ghost_01"),
            "--deltas",
            "--out",
            str(path),
        ]
    )

    assert code == EXIT_OK
    assert path.stat().st_size > MINIMUM_PAGE_BYTES


def test_an_edited_config_changes_the_report(kit_dir: Path, tmp_path: Path) -> None:
    config = json.loads((kit_dir / "exercise.json").read_text(encoding="utf-8"))
    config["speed_range_mm_s"] = [0.0, 1000.0]
    edited = tmp_path / "exercise.json"
    edited.write_text(json.dumps(config), encoding="utf-8")
    original = tmp_path / "original.pdf"
    relaxed = tmp_path / "relaxed.pdf"

    for exercise, out in ((kit_dir / "exercise.json", original), (edited, relaxed)):
        main(
            [
                "report",
                str(kit_dir / "attempt_01"),
                "--exercise",
                str(exercise),
                "--out",
                str(out),
            ]
        )

    assert original.read_bytes() != relaxed.read_bytes()
