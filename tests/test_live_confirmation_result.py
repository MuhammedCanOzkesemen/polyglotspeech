"""The decision in docs/live-confirmation-result.md follows from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyglotspeech.eval.live import failed_limits

RESULT = Path(__file__).resolve().parents[1] / "results" / "live-confirmation-a25ee4c0737b"


def _setting(system: str, name: str) -> dict[str, Any]:
    results = json.loads((RESULT / "summary.json").read_text("utf-8"))["results"]
    found: list[dict[str, Any]] = [
        result
        for result in results
        if (result["system"], result["set"]) == (system, name)
        and result.get("interval") in (None, 2.0)
        and result.get("gate") in (None, True)
    ]
    assert len(found) == 1
    return found[0]


def test_the_setting_met_every_limit_once() -> None:
    ours = _setting("cohere", "all")
    assert ours["recordings"] == 400
    assert failed_limits(ours, _setting("560", "all")) == []
    proposal = json.loads((RESULT / "proposal.json").read_text("utf-8"))
    assert proposal["usable"]
    assert proposal["confirmed"]
    assert proposal["reused_measurements"] == 0


def test_the_weak_groups_are_reported() -> None:
    document = (RESULT.parents[1] / "docs" / "live-confirmation-result.md").read_text("utf-8")
    for name in ("little silence", "parliament"):
        median = _setting("cohere", name)["first_text"][0]
        assert median > 2.0
        assert f"{median:.2f} s" in document


def test_no_transcripts_are_stored() -> None:
    assert not list(RESULT.glob("*.jsonl"))
