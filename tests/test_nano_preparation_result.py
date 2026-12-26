"""The decisions in docs/nano-finetuning-preparation.md follow from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/nano-preparation-a211f74"
DOCUMENT = (ROOT / "docs/nano-finetuning-preparation.md").read_text("utf-8")


def _read(name: str) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((RESULTS / name).read_text("utf-8"))
    return found


def test_the_rule_gives_the_documented_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    study = pytest.importorskip("label_study")
    labels = _read("labels.json")
    tables = [{name: labels[key][name] for name in study.CHECKS} for key in ("choose", "commands")]
    assert study.choose(*tables) == labels["chosen"] == study.PRESENT
    for name in ("none", study.PRESENT, "confidence 0.95", "Whisper the same"):
        assert f"{100 * tables[0][name]['wrong_words']:.2f}%" in DOCUMENT
        assert f"{100 * tables[1][name]['wrong_words']:.2f}%" in DOCUMENT


def test_nothing_shared_is_left() -> None:
    found = _read("independence.json")
    assert set(found["speakers in both"].values()) == {0}
    assert not any(found["sentences"]["found"].values())
    after = found["videos after the rules"]
    assert not any(after["found"].values())
    assert found["videos"]["recordings"] - after["recordings"] == 18
    assert f"{after['recordings']:,} video recordings remain" in DOCUMENT
