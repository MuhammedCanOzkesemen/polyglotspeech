"""The times in docs/nano-training-plan.md follow from the stored measurements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
REHEARSAL = ROOT / "results/nano-rehearsal-dc158fa"
DOCUMENT = (ROOT / "docs/nano-training-plan.md").read_text("utf-8")


def _read(path: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return found


def test_the_time_of_the_labels() -> None:
    sound = _read(REHEARSAL / "sound.json")
    hours = {name: found["hours"] for name, found in sound.items() if isinstance(found, dict)}
    short = hours["train, videos"] + hours["select, videos"]
    long = sum(hours[f"train, {name}"] for name in ("parliament", "books", "sentences", "English"))
    assert f"{short + long:.1f} hours of speech to label" in DOCUMENT
    speed = _read(ROOT / "results/nano-trial-70f2e57/result.json")["labels"]
    each = speed["speech_seconds_per_second"]
    assert short / each["short"] + long / each["long"] == pytest.approx(55 / 60, abs=0.1)


def test_the_limit_for_books_follows_the_rule() -> None:
    sound = _read(REHEARSAL / "books.json")["train, books"]
    assert (sound["listed"], sound["kept"]) == (120, 78)
    assert sound["hours"] / 0.5 == pytest.approx(0.65, abs=0.02)
    assert "| Books, 120 recordings | 22% | 65% | 3.5% |" in DOCUMENT


def test_a_rehearsal_is_never_a_success() -> None:
    table = _read(REHEARSAL / "rehearsal-evaluation.json")
    assert not table["complete"]
    assert not table["success"]
