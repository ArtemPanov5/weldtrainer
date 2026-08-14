"""Shared fixtures: locating the data kit and building synthetic packages."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCERPTS_ROOT = Path(__file__).resolve().parent / "fixtures" / "kit_excerpts"

# Read once, when Qt is first used, so it has to be set before any test module imports
# PySide6 — which is why it lives in the conftest rather than in the Qt tests themselves.
#
# Opening a real video makes Qt raise the FFmpeg log level and dump the stream's whole
# metadata block, and the off-screen platform adds a font and an RHI warning of its own. All
# of it goes to file descriptor 2 underneath pytest's capture, so `pytest -q` would print a
# screenful of "errors" at anyone following the README. `qt.*=false;default=false` is the
# narrowest rule that covers all three; it is a default, so `QT_LOGGING_RULES=` in the
# environment still hands the noise back for debugging.
os.environ.setdefault("QT_LOGGING_RULES", "qt.*=false;default=false")

BASE_META: dict[str, Any] = {
    "package_type": "attempt",
    "attempt_id": "a-test-0001",
    "student_name": "Тестов Т.",
    "exercise_id": "ex-line-01",
    "recorded_at": "2026-06-30T14:02:11+03:00",
    "video_file": "video.mp4",
    "video_start_ts_ms": 1_000_000,
    "video_resolution": [1280, 720],
    "video_fps": 30,
    "px_per_mm": 4.0,
    "origin_px": [100, 100],
    "source_params": {"current_A": 90, "voltage_V": 23, "electrode_mm": 3.0},
}

PackageBuilder = Callable[..., Path]


@pytest.fixture(scope="session")
def kit_dir() -> Path:
    """Locate the data kit, which lives outside the repository.

    Returns:
        The kit directory, taken from ``WELDTRAINER_KIT`` or from ``../kit``.
    """
    override = os.environ.get("WELDTRAINER_KIT")
    candidate = Path(override) if override else REPO_ROOT.parent / "kit"
    if not (candidate / "exercise.json").is_file():
        pytest.skip(f"data kit not found at {candidate}; set WELDTRAINER_KIT to point at it")
    return candidate


@pytest.fixture(scope="session")
def excerpts_dir() -> Path:
    """Return the directory holding the excerpts cut from the kit."""
    return EXCERPTS_ROOT


@pytest.fixture
def make_package(tmp_path: Path) -> PackageBuilder:
    """Return a builder for synthetic packages under ``tmp_path``.

    The builder writes ``meta.json``, ``metrics.jsonl`` and (unless asked otherwise) an empty
    ``video.mp4``, so that a package with no defects produces a report with no issues at all.
    """

    def build(
        records: Iterable[Mapping[str, Any] | str] = (),
        *,
        name: str = "package",
        meta_overrides: Mapping[str, Any] | None = None,
        drop_meta: Iterable[str] = (),
        with_video: bool = True,
        with_meta: bool = True,
    ) -> Path:
        package = tmp_path / name
        package.mkdir(parents=True, exist_ok=True)

        if with_meta:
            meta = dict(BASE_META)
            meta.update(meta_overrides or {})
            for key in drop_meta:
                meta.pop(key, None)
            package.joinpath("meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        lines = [
            record if isinstance(record, str) else json.dumps(record) for record in records
        ]
        text = "\n".join(lines) + "\n" if lines else ""
        package.joinpath("metrics.jsonl").write_text(text, encoding="utf-8")

        if with_video:
            package.joinpath("video.mp4").write_bytes(b"")
        return package

    return build


@pytest.fixture
def excerpt_package(tmp_path: Path) -> Callable[[str], Path]:
    """Return a builder that copies one excerpt into ``tmp_path``.

    Excerpts are copied rather than loaded in place so that a test may add or remove files
    without touching the checked-in fixtures.
    """

    def build(name: str) -> Path:
        destination = tmp_path / name
        shutil.copytree(EXCERPTS_ROOT / name, destination)
        return destination

    return build
