from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = pytest.importorskip("short_commands_study")
    assert isinstance(module, ModuleType)
    return module


def test_mistakes_are_as_many_as_the_word_errors(study: ModuleType) -> None:
    assert study.mistakes("włącz radio", "włącz radio") == []
    assert study.mistakes("włącz radio", "włączę radio") == [("włącz", "włączę", 1)]
    assert study.mistakes("open f m", "") == [("open f m", "", 3)]
    # Two words that became one stand together.
    (joined,) = study.mistakes("włącz gniazdko wemo", "włącz gniazdkowemu")
    assert joined == ("gniazdko wemo", "gniazdkowemu", 2)


@pytest.mark.parametrize(
    ("said", "written", "kind"),
    [
        ("cześć", "", "nothing written"),
        ("akcje", "akcję", "same sound"),
        ("morze", "może", "same sound"),
        ("na pewno", "napewno", "same sound"),
        ("graj", "gra", "one sound"),
        ("włącz", "włączyć", "one sound"),
        ("usuń", "absolutnie", "other"),
        ("", "tak", "other"),
    ],
)
def test_rules_of_pronunciation(study: ModuleType, said: str, written: str, kind: str) -> None:
    assert study.sort_by_rule(said, written) == kind


def test_distance(study: ModuleType) -> None:
    assert study.distance("kot", "kot") == 0
    assert study.distance("kot", "koty") == study.distance("kot", "kos") == 1
    assert study.distance("", "abc") == 3


def test_the_decision_follows_from_the_stored_classes() -> None:
    folder = Path(__file__).resolve().parents[1] / "results" / "short-commands-58ef316"
    places = json.loads((folder / "classes.json").read_text("utf-8"))
    summary = json.loads((folder / "summary.json").read_text("utf-8"))
    training = {"one sound", "other"}
    total = sum(place["words"] for place in places)
    assert total == summary["product"]["wrong_words"]
    against = sum(
        place["words"]
        for place in places
        if place["class"] in training and place.get("or", "other") in training
    )
    in_favour = sum(
        place["words"] for place in places if training & {place["class"], place.get("or")}
    )
    # Neither "at least half" nor "below half" holds for every doubt: not decided.
    assert (against, in_favour) == (49, 60)
    assert against < total / 2 < in_favour
    assert all(set(place) <= {"command", "class", "or", "words"} for place in places)


def test_neither_repair_met_the_rule_that_was_fixed_before() -> None:
    folder = Path(__file__).resolve().parents[1] / "results" / "short-commands-confirmation-9c9a8eb"
    result = json.loads((folder / "summary.json").read_text("utf-8"))
    speech, sounds = result["sets"]["deciding"], result["sets"]["sounds"]
    for name in ("loudness", "retry", "both"):
        assert result["verdicts"][name]["answer"] == "rejected"
        assert speech[name]["difference_in_right_percent"][0] <= 0  # no benefit was shown
        assert speech[name]["right"] == speech["reference"]["right"] + (
            speech[name]["won"] - speech[name]["lost"]
        )
        assert sounds[name]["with_text"] > sounds["reference"]["with_text"]
