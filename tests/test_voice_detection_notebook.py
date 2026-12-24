"""Rehearses notebooks/voice_detection.ipynb without a GPU, on the texts of experiment C1."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.eval import robust_choice
from tests.test_engine_notebook import ENVIRONMENT, _read, _write
from tests.test_robustness_notebook import _spoil

ROOT = Path(__file__).resolve().parents[1]
C1 = ROOT / "results" / "robustness-317c2f60e5d5"
CLIPS = {"generated": 57, "recorded": 200}


class Player:
    """Answers the commands. The real parser checks every one of them first."""

    def __init__(self, losing: str | None = None, broken: str | None = None) -> None:
        self.losing = losing  # the mode in which speech disappears
        self.broken = broken
        self.played: list[str] = []
        self.commit = ""

    def play(self, arguments: list[str]) -> None:
        args = cli._build_parser().parse_args(arguments)
        self.played.append(args.command)
        if self.broken and self.broken in " ".join(arguments):
            raise subprocess.CalledProcessError(1, arguments)
        if args.command == "judge":
            if status := cli.main(arguments):
                raise subprocess.CalledProcessError(status, arguments)
            return
        assert cli._is_usable(cli.Choice(args.model, args.engine))
        mode = args.detection_mode if args.voice_detection else None
        environment = ENVIRONMENT | {"installed_commit": self.commit}
        if args.command == "nonspeech":
            assert args.recorded
            spoken = mode is None and args.model.startswith("bitig")
            groups = {k: {"clips": n, "clips_with_text": n * spoken} for k, n in CLIPS.items()}
            languages = {
                lang.value: {"groups": groups} for lang in cli._supported_languages(args.model)
            }
            _write(args.output, {"languages": languages, "environment": environment})
            return
        assert args.command == "eval"
        assert args.split.value == "validation"
        assert not args.final_test
        assert cli._conditions_allowed(args)
        for name in args.condition or [None]:
            self._evaluate(args, mode, name, environment)

    def _evaluate(self, args: Any, mode: str | None, name: str | None, environment: Any) -> None:
        names = {"fleurs": f"{args.lang.value}-fleurs", "mediaspeech": "tr-mediaspeech"}
        source = C1 / names.get(args.dataset, args.dataset) / f"{args.model}@{args.engine}"
        source /= "clean" if name == "waiting" else name or ""
        lines = (source / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
        utterances = [json.loads(line) for line in lines][: args.limit]
        if mode and mode == self.losing:
            utterances = [_spoil(u) if i % 5 == 0 else u for i, u in enumerate(utterances)]
        kinds = utterances[0]["words"]
        words = {kind: sum(u["words"][kind] for u in utterances) for kind in kinds}
        errors = words["substitutions"] + words["deletions"] + words["insertions"]
        config = _read(source / "summary.json")["config"] | {
            "condition": None if name == "clean" else name,
            "voice_detection": mode is not None,
            "detection_mode": mode,
        }
        metrics = {
            "num_utterances": len(utterances),
            "words": words,
            "wer": errors / words["reference_length"],
        }
        directory = args.output_dir / (name or "")
        summary = {"config": config, "environment": environment, "metrics": metrics}
        _write(directory / "summary.json", summary)
        text = "".join(json.dumps(u) + "\n" for u in utterances)
        (directory / "utterances.jsonl").write_text(text, encoding="utf-8")


def _run(player: Player, monkeypatch: pytest.MonkeyPatch, folder: Path) -> dict[str, Any]:
    """Execute every code cell in order and return what the notebook proposes."""
    folder.mkdir(exist_ok=True)
    notebook = _read(ROOT / "notebooks" / "voice_detection.ipynb")
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    player.commit = pinned[1]

    def run(command: list[str], **options: object) -> SimpleNamespace:
        if command[1:3] == ["-m", "polyglotspeech"]:
            player.play(command[3:])
        return SimpleNamespace(stdout=player.commit + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(robust_choice, "REPLICATES", 200)
    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code
    return _read(folder / "voice-detection-report" / "proposal.json")


def _proposals(result: dict[str, Any]) -> list[str]:
    return [part["proposal"] for part in result["models"].values()]


def test_the_simple_solution_wins_if_both_keep_the_speech(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _run(Player(), monkeypatch, tmp_path)

    assert "FAILED" not in capsys.readouterr().out
    assert result["usable"], result["checks"]
    assert _proposals(result) == ["leveled", "leveled"]
    # Bitig writes text for every sound if nothing protects it.
    assert not result["models"]["bitig-large-v1"]["quiet_without_speech"]["none"]


def test_a_mode_that_loses_speech_is_not_proposed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _run(Player(losing="leveled"), monkeypatch, tmp_path)
    assert result["usable"]
    assert _proposals(result) == ["gate", "gate"]


def test_a_run_that_broke_off_is_continued(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    first = _run(Player(broken="nonspeech"), monkeypatch, tmp_path / "first")
    assert not first["usable"]
    assert first["models"] is None

    report = tmp_path / "second" / "input" / "output" / "voice-detection-report"
    shutil.copytree(tmp_path / "first" / "voice-detection-report", report)
    shutil.rmtree(report / "edacc" / "gate")
    second = Player()
    result = _run(second, monkeypatch, tmp_path / "second")

    assert second.played.count("eval") == 1
    assert second.played.count("nonspeech") == 6
    assert result["usable"], result["checks"]
