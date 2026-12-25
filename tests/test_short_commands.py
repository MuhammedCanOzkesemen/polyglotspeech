from __future__ import annotations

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
