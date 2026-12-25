"""The decision in docs/live-preview-result.md follows from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polyglotspeech.eval.live import failed_limits

RESULT = Path(__file__).resolve().parents[1] / "results" / "live-preview-e723fe9ec99e"
WRONG, FIRST, FIXED = "wrong_in_preview", "first_text", "fixed_but_changed"
SPEED = "real_time_factor_preview"


def _read(name: str) -> Any:
    return json.loads((RESULT / name).read_text(encoding="utf-8"))


def _setting(language: str, system: str, interval: float | None = None) -> dict[str, Any]:
    found: list[dict[str, Any]] = [
        result
        for result in _read("summary.json")["results"]
        if (result["language"], result["system"], result["set"]) == (language, system, "all")
        and result.get("interval") == interval
        and result.get("gate") in (None, True)
    ]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize(
    ("language", "interval", "missed"),
    [
        ("pl", 0.5, [SPEED]),
        ("pl", 1.0, [FIRST]),
        ("pl", 2.0, []),
        ("en", 0.5, [WRONG, FIXED, SPEED]),
        ("en", 1.0, [WRONG, FIRST]),
        ("en", 2.0, [WRONG, FIRST]),
    ],
)
def test_limits_that_each_setting_misses(language: str, interval: float, missed: list[str]) -> None:
    ours = _setting(language, "cohere", interval)
    assert failed_limits(ours, _setting(language, "560")) == missed


def test_the_planned_test_was_not_passed_in_either_language() -> None:
    proposal = _read("proposal.json")
    assert proposal["usable"]
    for result in proposal["languages"].values():
        assert result["candidate"] == "none from this test"


def test_no_transcripts_are_stored() -> None:
    assert not list(RESULT.glob("*.jsonl"))
