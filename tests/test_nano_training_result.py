"""The training of Nano: verdict, choice and document follow from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polyglotspeech.eval.finetuning import choose

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/nano-training-dc158fa"
DOCUMENT = (ROOT / "docs/nano-training-result.md").read_text("utf-8")


def _read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((RUN / f"{name}.json").read_text("utf-8"))
    return found


def test_three_criteria_are_missed() -> None:
    table = _read("evaluation")
    assert table["complete"]
    assert not table["success"]
    missed = [name for name, met in table["met"].items() if not met]
    assert missed == ["1 commands", "7 invented text", "8 loops, speed, size"]
    before, after = table["sets"]["commands"]["wrong"]
    assert after > 0.9 * before
    assert table["text_for_sounds"][1] > table["text_for_sounds"][0] + 2
    assert table["new_loops"] > 0


def test_both_calculations_agree() -> None:
    table, second = _read("evaluation"), _read("analysis")["criteria"]
    for name, found in table["sets"].items():
        for key in ("recordings", "words", "wrong", "wer"):
            assert second[name][key] == found[key], name
        # The intervals are drawn with other random numbers.
        assert second[name]["points_interval"] == pytest.approx(found["interval"], abs=0.1)
    assert second["nothing written"] == table["nothing_written"]
    assert second["text for sounds"] == table["text_for_sounds"]
    assert second["new loops"] == table["new_loops"]
    assert second["median seconds"] == table["median_seconds"]


def test_the_checkpoint_was_chosen_by_the_rule() -> None:
    choice = _read("choice")
    assert choose(choice["start"], choice["candidates"]) == choice["chosen"]
    assert choice["adapter_sha256"] == _read("evaluation")["adapter_sha256"]


def test_every_new_loop_is_a_sound_without_speech() -> None:
    analysis = _read("analysis")
    classes = analysis["sounds"]["by_class"].values()
    assert sum(found["new_loops"] for found in classes) == analysis["criteria"]["new loops"]
    assert analysis["loops_in_speech"]["new"] == 0


def test_the_document_has_the_stored_numbers() -> None:
    analysis = _read("analysis")
    for found in analysis["commands_by_length"].values():
        before, after, teacher = found["wrong"]
        fewer = f"{100 * (1 - after / before):.0f}%"
        line = f"| {found['recordings']} | {before} | {after} | {fewer} | {teacher} |"
        assert line in DOCUMENT
    before, after, teacher = analysis["numbers"]["wrong_numbers_as_words"]
    fewer = "11.3% (6.6 to 15.7)"
    assert f"| Numbers as words | {before} | {after} | {fewer} | {teacher} |" in DOCUMENT
