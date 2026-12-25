from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = pytest.importorskip("short_commands_confirmation")
    assert isinstance(module, ModuleType)
    return module


def _rows(repaired: int, broken: int, invented: int = 0) -> list[dict[str, Any]]:
    """Every deciding set has 100 recordings, of which "loudness" repairs and breaks some."""

    def row(group: str, number: int, said: str, before: str, after: str) -> dict[str, Any]:
        def answer(text: str) -> dict[str, Any]:
            return {"text": text, "seconds": 1.0, "heard": True, "second": False}

        first, second = answer(before), answer(after)
        texts = {"reference": first, "retry": first, "loudness": second, "both": second}
        return {"set": group, "speaker": f"{group} {number}", "said": said} | texts

    rows = []
    for group in ("commands", "more commands", "single words"):
        for number in range(100):
            before = "nie" if number < repaired else "tak"
            after = "nie" if number >= 100 - broken else "tak"
            rows.append(row(group, number, "tak", before, after))
    rows += [row("sounds", n, "", "", "ha" if n < invented else "") for n in range(50)]
    return [*rows, row("sentences", 0, "dobry dzień", "dobry dzień", "dobry dzień")]


@pytest.mark.parametrize(
    ("repaired", "broken", "invented", "answer"),
    [
        (8, 0, 0, "confirmed"),
        (8, 0, 2, "confirmed"),
        (8, 0, 3, "rejected"),
        (0, 0, 0, "harmless, not shown"),
        (0, 8, 0, "rejected"),
    ],
)
def test_the_rule(
    study: ModuleType, repaired: int, broken: int, invented: int, answer: str
) -> None:
    assert study.verdict(_rows(repaired, broken, invented), "loudness")["answer"] == answer


def test_recordings_of_earlier_studies_are_left_out(study: ModuleType) -> None:
    items = [[number] for number in range(10)]
    left = study.without(items, study.evenly(items, 2))
    assert [number for (number,) in left] == [1, 2, 3, 4, 6, 7, 8, 9]
