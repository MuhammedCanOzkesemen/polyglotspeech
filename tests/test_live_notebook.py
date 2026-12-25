"""Rehearses notebooks/live_preview.ipynb without a GPU. The comparison is the real script."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAID = [
    "obudź",
    "mnie",
    "jutro",
    "o",
    "ósmej",
    "rano",
    "i",
    "włącz",
    "spokojną",
    "muzykę",
    "w",
    "salonie",
    "proszę",
    "bardzo",
]


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("resource")  # Linux
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = pytest.importorskip("live_study")
    assert isinstance(module, ModuleType)
    return module


class Player:
    """Answers the commands with recordings of 14 words in 7 seconds."""

    counts = {"pl": 400, "en": 280}  # noqa: RUF012 - replaced by the rehearsal of the confirmation

    def __init__(self, study: ModuleType, seconds: float = 0.3, broken: str | None = None) -> None:
        self.study = study
        self.seconds = seconds  # that Cohere needs for one attempt
        self.broken = broken
        self.commit = ""
        self.played: list[tuple[str, str]] = []

    def play(self, arguments: list[str], known: dict[str, dict[str, float]]) -> None:
        if arguments[0] == "compare":
            self.study.compare(Path(arguments[1]), Path(arguments[2]))
            return
        _, language, system, output, *options = arguments
        limit = "--limit" in options
        self.played.append((language, system))
        if self.broken == f"{language}-{system}" and not limit:
            raise subprocess.CalledProcessError(1, arguments)
        count = 2 if limit else self.counts[language]
        wrong = round(known[language][system] / 100 * count * len(SAID))
        machine = {"device": "Tesla T4", "precision": "fp16", "commit": self.commit}
        lines = []
        for number in range(count):
            mistakes = wrong // count + (number < wrong % count)
            words = [*SAID[: len(SAID) - mistakes], *["źle"] * mistakes]
            row = {"language": language, "system": system, "set": "read", "number": number}
            row |= {"speaker": "", "duration": 7.25, "onset": 0.25, "reference": " ".join(SAID)}
            row |= self._cohere(words) if system == "cohere" else self._nemotron(words)
            lines.append(json.dumps(row | {"machine": machine}) + "\n")
        Path(output).write_text("".join(lines), encoding="utf-8")

    def _cohere(self, words: list[str]) -> dict[str, Any]:
        def attempt(count: int) -> dict[str, Any]:
            text = " ".join(words[:count])
            return {"text": text, "seconds": self.seconds, "speech": count > 0, "detector": 0.01}

        return {"beginnings": [attempt(n) for n in range(14)], "final": attempt(14)}

    def _nemotron(self, words: list[str]) -> dict[str, Any]:
        # One word in five is wrong while somebody speaks.
        shown = ["źle" if n % 5 == 0 else word for n, word in enumerate(words)]
        states = [{"text": " ".join(shown[:n]), "heard": 0.56 * (n + 1)} for n in range(14)]
        return {"states": states, "blocks": [0.05] * 14, "own_text": " ".join(words)}


def _run(
    player: Player, monkeypatch: pytest.MonkeyPatch, folder: Path, name: str = "live_preview"
) -> dict[str, Any]:
    """Execute every code cell in order and return what the notebook proposes."""
    folder.mkdir(exist_ok=True)
    notebook = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text("utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    player.commit = pinned[1]
    variables: dict[str, Any] = {}

    def run(command: list[str], **options: object) -> SimpleNamespace:
        if command[0] == sys.executable and command[1].endswith("live_study.py"):
            player.play(command[2:], variables["KNOWN"])
        return SimpleNamespace(stdout=player.commit + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(folder)
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code
    result: dict[str, Any] = json.loads(
        (folder / f"{name.replace('_', '-')}-report" / "proposal.json").read_text("utf-8")
    )
    return result


def test_a_fast_and_calm_preview_becomes_the_candidate(
    study: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = _run(Player(study), monkeypatch, tmp_path)
    assert "FAILED" not in capsys.readouterr().out
    assert result["usable"], result["checks"]
    for language in ("pl", "en"):
        assert result["languages"][language]["candidate"] == "Cohere, all words"


def test_a_slow_preview_is_refused(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _run(Player(study, seconds=1.4), monkeypatch, tmp_path)
    assert result["usable"], result["checks"]
    polish = result["languages"]["pl"]
    assert polish["candidate"] == "none from this test"
    assert not polish["passed"]["fast enough"]


def test_a_run_that_broke_off_is_continued(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = _run(Player(study, broken="en-1120"), monkeypatch, tmp_path / "first")
    assert not first["usable"]
    assert first["languages"] is None

    report = tmp_path / "second" / "input" / "output" / "live-preview-report"
    shutil.copytree(tmp_path / "first" / "live-preview-report", report)
    second = Player(study)
    result = _run(second, monkeypatch, tmp_path / "second")
    assert second.played == [("en", "1120")]
    assert result["reused_measurements"] == 7
    assert result["usable"], result["checks"]
