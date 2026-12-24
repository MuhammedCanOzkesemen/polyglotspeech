"""Rehearses notebooks/robustness.ipynb without a GPU.

The notebook's own code, the decision rules and ``judge`` and ``confidence`` are real. Runs that
need a GPU are replaced by the texts that the same models wrote in experiments B and C3.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.asr.engines import CTRANSLATE2, TRANSFORMERS
from polyglotspeech.eval import flags, robust_choice
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.system import Timing, summarize_waiting
from polyglotspeech.languages import Language
from tests.fakes import recorded_settings
from tests.test_engine_notebook import ENVIRONMENT, _rate, _read, _write

ROOT = Path(__file__).resolve().parents[1]
C3 = ROOT / "results" / "engine-comparison-c847e89c13c9"
B = ROOT / "results" / "model-comparison-8662d1cd95b0"
COHERE = "cohere-transcribe-2"
SEGMENTS = 1200


def _source(dataset: str, language: str, model: str, engine: str) -> Path:
    if model == "large-v3" and language != "tr":
        return B / f"{language}-fleurs" / model
    if dataset == "mediaspeech":
        engine = TRANSFORMERS  # C3 did not run this set in CTranslate2
    return C3 / f"{language}-{dataset}" / f"{model}@{engine}"


@cache
def _utterances(source: Path) -> list[dict[str, Any]]:
    lines = (source / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
    utterances = [json.loads(line) for line in lines]
    return [u for u in utterances if u["duration_seconds"] <= 30]


def _spoil(utterance: dict[str, Any]) -> dict[str, Any]:
    """A fluent text of the right length in which half of the words are wrong."""
    words = utterance["reference_normalized"].split()
    wrong = [f"q{'abcdefghij'[i % 10]}{'klmnopq'[i % 7]}" for i in range(len(words))]
    text = " ".join(w if i % 2 else wrong[i] for i, w in enumerate(words))
    counts = word_errors(utterance["reference_normalized"], text)
    spoiled = {kind: getattr(counts, kind) for kind in utterance["words"]}
    return {
        **utterance,
        "hypothesis": text,
        "hypothesis_normalized": text,
        "words": spoiled,
        "confidence": 0.2,
    }


class Player:
    """Answers the commands of the notebook. The real parser checks every one of them first."""

    def __init__(self, cohere_fails_in_noise: bool = False, broken: str | None = None) -> None:
        self.cohere_fails_in_noise = cohere_fails_in_noise
        self.broken = broken
        self.played: list[str] = []
        self.commit = ""

    def play(self, arguments: list[str]) -> None:
        args = cli._build_parser().parse_args(arguments)
        self.played.append(args.command)
        if self.broken and self.broken in " ".join(arguments):
            raise subprocess.CalledProcessError(1, arguments)
        if args.command in {"judge", "confidence"}:
            if status := cli.main(arguments):
                raise subprocess.CalledProcessError(status, arguments)
            return
        report = {
            "eval": self._evaluate,
            "nonspeech": self._nonspeech,
            "detect-language": self._detect_language,
            "system": self._system,
            "wrong-language": self._wrong_language,
        }[args.command](args)
        if report is not None:
            environment = ENVIRONMENT | {"installed_commit": self.commit}
            _write(args.output, report | {"environment": environment})

    def _evaluate(self, args: Any) -> None:
        assert args.split.value == "validation"
        assert not args.final_test
        assert cli._is_usable(cli.Choice(args.model, args.engine), args.lang)
        assert cli._conditions_allowed(args)
        assert not args.output_dir.exists()
        for name in args.condition or [None]:
            self._write_run(args, name)

    def _write_run(self, args: Any, name: str | None) -> None:
        conversation = args.dataset in {"ami-headset", "ami-table", "edacc"}
        dataset = "fleurs" if conversation else args.dataset
        source = _source(dataset, args.lang.value, args.model, args.engine)
        extra: dict[str, Any] = {"confidence": 0.9, "group": None}
        utterances = [u | extra for u in _utterances(source)]
        if conversation:
            utterances = [
                {
                    **utterances[i % len(utterances)],
                    "row_index": i,
                    "sample_id": i % 40,
                    "group": f"accent {i % 8}",
                    "duration_seconds": 0.5 if i % 6 == 0 else 5.0,
                }
                for i in range(SEGMENTS)
            ]
        if self.cohere_fails_in_noise and args.model == COHERE and (name or "table") != "clean":
            utterances = [_spoil(u) if i % 5 == 0 else u for i, u in enumerate(utterances)]
        utterances = utterances[: args.limit]
        words = {kind: sum(u["words"][kind] for u in utterances) for kind in utterances[0]["words"]}
        summary = {
            "config": _read(source / "summary.json")["config"]
            | recorded_settings(args.engine, args.model)
            | {
                "condition": None if name == "clean" else name,
                "voice_detection": args.voice_detection,
                "word_replacements": None,
            },
            "environment": ENVIRONMENT | {"installed_commit": self.commit},
            "metrics": {"num_utterances": len(utterances), "words": words, "wer": _rate(words)},
        }
        directory = args.output_dir / name if name else args.output_dir
        _write(directory / "summary.json", summary)
        text = "".join(json.dumps(u) + "\n" for u in utterances)
        (directory / "utterances.jsonl").write_text(text, encoding="utf-8")

    def _nonspeech(self, args: Any) -> dict[str, Any]:
        assert args.recorded
        with_text = 0 if args.voice_detection else 40
        groups = {
            "generated": {"clips": 57, "clips_with_text": with_text},
            "recorded": {"clips": 200, "clips_with_text": with_text + 3},
        }
        return {
            "languages": {
                language.value: {"groups": groups}
                for language in cli._supported_languages(args.model)
            }
        }

    def _detect_language(self, args: Any) -> dict[str, Any]:
        assert cli._conditions_allowed(args)
        others = [language.value for language in Language if language is not args.lang]
        part = {"false_alarms": 0.01, "noticed": dict.fromkeys(others, 0.99)}
        return {"conditions": {name: {**part, "median_seconds": 0.05} for name in args.condition}}

    def _system(self, args: Any) -> dict[str, Any]:
        languages = dict(args.route)
        assert all(cli._is_usable(choice, language) for language, choice in languages.items())
        timings = [
            Timing(language, seconds, 0.5 + seconds / 100, {"transcribe": 0.4})
            for language in languages
            for seconds in (4.0, 10.0, 20.0)
        ]
        return {
            "recordings": {language.value: args.limit for language in languages},
            "load_seconds": {"a model": 20.0},
            "waiting_by_users": {str(users): summarize_waiting(timings) for users in args.users},
            "gpu_memory_gb": {"device_used": 8.0},
            "peak_host_memory_gb": 5.0,
        }

    def _wrong_language(self, args: Any) -> dict[str, Any]:
        ((selected, choice),) = args.route
        assert args.spoken is not selected
        assert cli._is_usable(choice, selected)
        group = {"clips": 50, "clips_with_warning": 3, "median_confidence": 0.8}
        return {"right": group, "wrong": group, "lower_confidence_share": 0.5}


def _run(player: Player, monkeypatch: pytest.MonkeyPatch, folder: Path) -> dict[str, Any]:
    """Execute every code cell in order and return what the notebook proposes."""
    folder.mkdir(exist_ok=True)
    notebook = _read(ROOT / "notebooks" / "robustness.ipynb")
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    commit = pinned[1]
    player.commit = commit

    def run(command: list[str], **options: object) -> SimpleNamespace:
        if command[1:3] == ["-m", "polyglotspeech"]:
            player.play(command[3:])
        return SimpleNamespace(stdout=commit + "\n")  # what the check of the commit expects

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(folder)
    for module in (robust_choice, flags):
        monkeypatch.setattr(module, "REPLICATES", 200)
    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code
    assert (folder / "robustness-report.zip").is_file()
    return _read(folder / "robustness-report" / "proposal.json")


def test_the_defaults_stay_if_nothing_changes_in_noise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _run(Player(), monkeypatch, tmp_path)

    output = capsys.readouterr().out
    assert "FAILED" not in output
    assert all(result["checks"].values()), result["checks"]
    assert result["usable"]
    assert {group: part["proposal"] for group, part in result["models"].items()} == {
        "Polish and English": "default",
        "Turkish": "default",
    }
    assert result["systems_within_limits"] == {"A": True, "B": True}
    # Too few bad texts to judge the confidence, but language detection works.
    assert result["proposed_system"] == "A"
    assert all(result["text_without_speech"].values())
    assert "accent 0" in output


def test_a_model_that_fails_in_noise_loses_and_a_useful_confidence_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _run(Player(cohere_fails_in_noise=True), monkeypatch, tmp_path)

    assert result["usable"]
    assert result["models"]["Polish and English"]["proposal"] == "challenger"
    assert result["models"]["Turkish"]["proposal"] == "default"
    assert result["proposed_system"] == "B"


def test_a_run_that_broke_off_is_continued(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    first = Player(broken="judge --baseline")
    result = _run(first, monkeypatch, tmp_path / "first")
    assert not result["usable"]
    assert result["proposed_system"] is None
    assert result["models"] is None

    report = tmp_path / "second" / "input" / "output" / "robustness-report"
    shutil.copytree(tmp_path / "first" / "robustness-report", report)
    # One condition is missing, and one set was measured by other code.
    shutil.rmtree(report / "pl-fleurs" / f"{COHERE}@{TRANSFORMERS}" / "room")
    other = report / "tr-mediaspeech" / f"bitig-large-v1@{CTRANSLATE2}" / "clean" / "summary.json"
    summary = _read(other)
    summary["environment"]["installed_commit"] = "1" * 40
    _write(other, summary)

    second = Player()
    result = _run(second, monkeypatch, tmp_path / "second")

    assert second.played.count("eval") == 2
    assert second.played.count("system") == 2  # waiting times are always measured again
    assert not {"nonspeech", "detect-language", "wrong-language"} & set(second.played)
    assert result["usable"]
    assert result["proposed_system"] == "A"


def test_a_late_failure_keeps_everything_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _run(Player(broken="detect-language --model small"), monkeypatch, tmp_path)
    assert not result["usable"]
    assert len(result["problems"]) >= 4
    assert len(list((tmp_path / "robustness-report").rglob("utterances.jsonl"))) > 50
    assert "DO NOT USE THIS RESULT" in capsys.readouterr().out


def test_a_model_that_does_not_run_stops_the_notebook_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    player = Player(broken="--dataset edacc")
    with pytest.raises(subprocess.CalledProcessError):
        _run(player, monkeypatch, tmp_path)
    assert len(player.played) == 7  # the trial only
