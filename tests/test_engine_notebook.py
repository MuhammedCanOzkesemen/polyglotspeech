"""Rehearses notebooks/engine_comparison.ipynb without a GPU.

The notebook's own code, ``polyglotspeech compare``, the summary of waiting times and the rules are
real. Only the runs that need a GPU are replaced: by stored results of experiments B and B2, and by
made-up waiting times.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.asr.engines import CTRANSLATE2, TRANSCRIBE_CPP, TRANSFORMERS
from polyglotspeech.eval import compare
from polyglotspeech.eval.system import Timing, summarize_waiting
from polyglotspeech.languages import Language
from tests.fakes import recorded_settings

ROOT = Path(__file__).resolve().parents[1]
WHISPER_RESULTS = ROOT / "results" / "model-comparison-8662d1cd95b0"
COHERE_RESULTS = ROOT / "results" / "cohere-comparison-4bc1009d719e"
COHERE = "cohere-transcribe-2"
ENVIRONMENT: dict[str, Any] = {
    "python": "3.13",
    "platform": "Linux",
    "device": "cuda",
    "device_name": "Tesla T4",
    "packages": {},
}


def _read(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def _write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def _rate(counts: dict[str, int]) -> float:
    errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    return errors / counts["reference_length"]


class Player:
    """Answers the commands of the notebook. The real parser checks every one of them first."""

    def __init__(
        self,
        broken: str | None = None,
        bitig_wins: bool = False,
        broken_command: str | None = None,
    ) -> None:
        self.broken = broken
        self.bitig_wins = bitig_wins
        self.broken_command = broken_command
        self.played: list[str] = []
        self.commit = ""
        self.media_clips = 0

    def play(self, arguments: list[str]) -> None:
        args = cli._build_parser().parse_args(arguments)
        self.played.append(args.command)
        if self.broken_command and self.broken_command in " ".join(arguments):
            raise subprocess.CalledProcessError(1, arguments)
        engines = {getattr(args, "engine", None)}
        engines |= {choice.engine for _, choice in getattr(args, "route", ())}
        if self.broken and self.broken in engines:
            raise subprocess.CalledProcessError(1, arguments)
        {
            "compare": lambda _: self._compare(arguments),
            "eval": self._evaluate,
            "nonspeech": self._nonspeech,
            "bench": self._bench,
            "system": self._system,
            "wrong-language": self._wrong_language,
        }[args.command](args)

    def _compare(self, arguments: list[str]) -> None:
        if status := cli.main(arguments):
            raise subprocess.CalledProcessError(status, arguments)

    def _evaluate(self, args: Any) -> None:
        assert args.split.value == "validation"
        assert not args.final_test
        choice = cli.Choice(args.model, args.engine)
        assert cli._is_usable(choice, args.lang)
        name = f"{args.lang.value}-{args.dataset}".replace("mediaspeech", "fleurs")
        # Whisper medium plays Bitig, and CTranslate2 loses accuracy: it plays Whisper small.
        actor = "medium" if args.model.startswith("bitig") else args.model
        actor = "small" if args.engine == CTRANSLATE2 else actor
        if self.bitig_wins and args.dataset == "mediaspeech":
            actor = {"bitig-large-v1": "large-v3", "large-v3": "small"}.get(args.model, actor)
        elif self.bitig_wins and args.model.startswith("bitig"):
            actor = "large-v3"
        source = (COHERE_RESULTS if actor == COHERE else WHISPER_RESULTS) / name / actor
        lines = (source / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
        utterances = [json.loads(line) for line in lines]
        utterances = [u for u in utterances if u["duration_seconds"] <= args.max_seconds]
        if args.dataset == "mediaspeech":
            utterances = [
                {**utterances[i % len(utterances)], "row_index": i, "sample_id": i}
                for i in range(self.media_clips)
            ]
        utterances = utterances[: args.limit]
        words, chars = (
            {kind: sum(u[unit][kind] for u in utterances) for kind in utterances[0][unit]}
            for unit in ("words", "chars")
        )
        metrics = {"num_utterances": len(utterances), "words": words, "chars": chars}
        metrics |= {"wer": _rate(words), "cer": _rate(chars)}
        config = _read(source / "summary.json")["config"] | {
            **recorded_settings(args.engine, args.model),
            "max_seconds": args.max_seconds,
        }
        summary = {
            "config": config,
            "environment": ENVIRONMENT | {"installed_commit": self.commit},
            "metrics": metrics,
        }
        _write(args.output_dir / "summary.json", summary)
        text = "".join(json.dumps(u) + "\n" for u in utterances)
        (args.output_dir / "utterances.jsonl").write_text(text, encoding="utf-8")

    def _nonspeech(self, args: Any) -> None:
        actor = "medium" if args.model.startswith("bitig") else args.model
        shutil.copy(WHISPER_RESULTS / f"nonspeech-{actor}.json", args.output)

    def _bench(self, args: Any) -> None:
        assert args.lang is Language.TURKISH
        actor = "medium" if args.model.startswith("bitig") else args.model
        shutil.copy(WHISPER_RESULTS / f"bench-{actor}-batch{args.batch_size}.json", args.output)

    def _system(self, args: Any) -> None:
        languages = dict(args.route)
        assert all(cli._is_usable(choice, language) for language, choice in languages.items())
        fast = TRANSCRIBE_CPP in {choice.engine for choice in languages.values()}
        timings = [
            Timing(language, seconds, (0.5 if fast else 1.0) + seconds / 100, {"transcribe": 0.4})
            for language in languages
            for seconds in (4.0, 10.0, 20.0)
        ]
        report = {
            "recordings": {language.value: args.limit for language in languages},
            "load_seconds": {"a model": 20.0},
            "waiting_by_users": {str(users): summarize_waiting(timings) for users in args.users},
            "gpu_memory_gb": {"device_used": 8.0},
            "peak_host_memory_gb": 5.0,
        }
        _write(args.output, report)

    def _wrong_language(self, args: Any) -> None:
        group = {"clips": 50, "clips_with_warning": 3, "median_confidence": 0.8}
        report = {"right": group, "wrong": group, "lower_confidence_share": 0.5}
        _write(args.output, report)


def _run(player: Player, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Execute every code cell in order and return the notebook's variables."""
    notebook = _read(ROOT / "notebooks" / "engine_comparison.ipynb")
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
    monkeypatch.chdir(tmp_path)
    fast = partial(compare.compare_error_rates, replicates=200)
    monkeypatch.setattr(compare, "compare_error_rates", fast)

    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        code = compile(source, f"cell {number}", "exec")
        exec(code, variables)  # noqa: S102 - the notebook is part of this repository
        player.media_clips = variables["UTTERANCES"]["tr-mediaspeech"]
    return variables


def test_the_notebook_runs_and_applies_the_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    variables = _run(Player(), monkeypatch, tmp_path)

    report = tmp_path / "engine-comparison-report"
    assert report.with_suffix(".zip").is_file()
    result = _read(report / "proposal.json")
    assert all(result["checks"].values())
    assert result["dropped_engines"] == {}
    # transcribe.cpp writes the same text and is faster. CTranslate2 loses accuracy here.
    assert result["passed"] == {TRANSFORMERS: True, TRANSCRIBE_CPP: True, CTRANSLATE2: False}
    assert result["proposed_system"] == TRANSCRIBE_CPP
    # Whisper medium plays Bitig and is worse, so large-v3 keeps Turkish or gives it to turbo.
    assert result["turkish_model"]["most_accurate"] == "large-v3"
    assert set(variables["one_user"](TRANSFORMERS)) == {"pl", "en", "tr"}
    output = capsys.readouterr().out
    assert "FAIL" not in output
    assert re.search(r"transcribe\.cpp +1 +tr +0\.60 +0\.69 +0\.70 +under 5 s: 0\.54", output)


def test_bitig_takes_turkish_if_it_is_better_outside_fleurs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _run(Player(bitig_wins=True), monkeypatch, tmp_path)

    result = _read(tmp_path / "engine-comparison-report" / "proposal.json")
    assert result["turkish_model"]["most_accurate"] == "bitig-large-v1"
    assert result["turkish_model"]["proposed"] in {"bitig-large-v1", "large-v3-turbo"}


def test_an_engine_that_does_not_run_is_dropped_and_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(Player(broken=TRANSCRIBE_CPP), monkeypatch, tmp_path)

    result = _read(tmp_path / "engine-comparison-report" / "proposal.json")
    assert set(result["dropped_engines"]) == {TRANSCRIBE_CPP}
    assert result["proposed_system"] == TRANSFORMERS
    assert "DROPPED transcribe.cpp: eval" in capsys.readouterr().out


def test_a_failure_of_the_reference_stops_the_notebook(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        _run(Player(broken=TRANSFORMERS), monkeypatch, tmp_path)


def _first_attempt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The folder that the first attempt left: every accuracy run, measured by its own commit."""
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    variables = _run(Player(), monkeypatch, earlier)
    report = tmp_path / "input" / "first-attempt" / "engine-comparison-report"
    shutil.copytree(earlier / "engine-comparison-report", report)
    for path in report.rglob("summary.json"):
        summary = _read(path)
        summary["environment"]["installed_commit"] = variables["FIRST_ATTEMPT"]
        _write(path, summary)
    return report


def test_a_complete_first_attempt_is_reused_and_only_the_rest_is_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _first_attempt(monkeypatch, tmp_path)
    player = Player()
    variables = _run(player, monkeypatch, tmp_path)

    assert not {"eval", "nonspeech"} & set(player.played)
    assert player.played.count("system") == 3
    result = _read(tmp_path / "engine-comparison-report" / "proposal.json")
    assert result["usable"]
    assert result["accuracy_measured_by"] == variables["FIRST_ATTEMPT"]
    assert result["proposed_system"] == TRANSCRIBE_CPP


@pytest.mark.parametrize("damage", ["missing run", "lost lines", "other commit"])
def test_a_first_attempt_that_is_not_exactly_right_is_measured_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    run = _first_attempt(monkeypatch, tmp_path) / "tr-fleurs" / f"large-v3@{CTRANSLATE2}"
    if damage == "missing run":
        shutil.rmtree(run)
    elif damage == "lost lines":
        lines = (run / "utterances.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
        (run / "utterances.jsonl").write_text("".join(lines[:-1]), encoding="utf-8")
    else:
        summary = _read(run / "summary.json")
        summary["environment"]["installed_commit"] = "0" * 40
        _write(run / "summary.json", summary)

    player = Player()
    _run(player, monkeypatch, tmp_path)

    assert player.played.count("eval") == 10 + 17  # the trial of every model, then every run
    result = _read(tmp_path / "engine-comparison-report" / "proposal.json")
    assert result["usable"]
    assert result["accuracy_measured_by"] == player.commit


@pytest.mark.parametrize(
    "command", ["bench --lang tr --model bitig", "compare --baseline", "system --route"]
)
def test_a_late_failure_keeps_the_measurements_and_proposes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    _run(Player(broken_command=command), monkeypatch, tmp_path)

    report = tmp_path / "engine-comparison-report"
    assert report.with_suffix(".zip").is_file()
    assert len(list(report.rglob("utterances.jsonl"))) == 17
    result = _read(report / "proposal.json")
    assert not result["usable"]
    assert result["problems"]
    assert result["proposed_system"] is None
    assert result["turkish_model"] is None
    assert "DO NOT USE THIS RESULT" in capsys.readouterr().out


def test_the_trial_notices_runs_that_cannot_be_compared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first attempt noticed it only after an hour."""

    def refuse(*_: object) -> None:
        raise compare.ComparisonError("The runs differ in decoding")

    monkeypatch.setattr(compare, "check_comparable", refuse)
    player = Player()
    with pytest.raises(compare.ComparisonError):
        _run(player, monkeypatch, tmp_path)
    assert player.played == ["eval"]
