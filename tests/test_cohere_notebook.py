"""Rehearses notebooks/cohere_comparison.ipynb without a GPU.

The notebook's own code, ``polyglotspeech compare`` and the selection rule are real. Only the runs
that need a GPU are replaced by stored results of experiment B; those of Whisper medium play Cohere.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.asr.cohere import COHERE_LANGUAGES
from polyglotspeech.eval import compare

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "results" / "model-comparison-8662d1cd95b0"
COHERE = "cohere-transcribe-2"


def _read(path: Path) -> dict[str, Any]:
    content: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return content


def _write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def _play(arguments: list[str]) -> None:
    """Answer one command of the notebook with stored results. The real parser checks it first."""
    args = cli._build_parser().parse_args(arguments)
    if args.command == "compare":
        assert cli.main(arguments) == cli.EXIT_OK
        return
    environment = _read(STORED / "pl-fleurs" / "medium" / "summary.json")["environment"]
    if args.command == "memory":
        both = len({model for _, model in args.route}) == 2
        gpu = {"peak_allocated": 7.7 if both else 3.4, "peak_reserved": 8.1, "device_used": 8.4}
        report = {"gpu_memory_gb": gpu, "peak_host_memory_gb": 5.2, "environment": environment}
        _write(args.output, report)
        return

    actor = "medium" if args.model == COHERE else args.model
    if args.command == "bench":
        shutil.copy(STORED / f"bench-{actor}-batch{args.batch_size}.json", args.output)
    elif args.command == "nonspeech":
        report = _read(STORED / f"nonspeech-{actor}.json")
        if args.model == COHERE:
            report["languages"] = {
                language.value: report["languages"][language.value] for language in COHERE_LANGUAGES
            }
        _write(args.output, report)
    else:
        assert args.command == "eval"
        assert args.split.value == "validation"
        assert not args.final_test
        name = "pl-babble" if args.babble_snr else f"{args.lang.value}-{args.dataset}"
        summary = _read(STORED / name / actor / "summary.json")
        summary["config"]["model"] = asdict(cli.MODELS[args.model])
        summary["config"]["precision"] = args.precision or "fp16"
        _write(args.output_dir / "summary.json", summary)
        shutil.copy(STORED / name / actor / "utterances.jsonl", args.output_dir)


def test_the_notebook_runs_from_the_first_to_the_last_cell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook = _read(ROOT / "notebooks" / "cohere_comparison.ipynb")
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    commit = pinned[1]

    def run(command: list[str], **options: object) -> SimpleNamespace:
        if command[1:3] == ["-m", "polyglotspeech"]:
            _play(command[3:])
        return SimpleNamespace(stdout=commit + "\n")  # what the check of the commit expects

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(tmp_path)
    # The numbers are not the point here, and the differences are large.
    fast = partial(compare.compare_error_rates, replicates=200)
    monkeypatch.setattr(compare, "compare_error_rates", fast)

    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        code = compile(source, f"cell {number}", "exec")
        exec(code, variables)  # noqa: S102 - the notebook is part of this repository

    report = tmp_path / "cohere-comparison-report"
    assert report.with_suffix(".zip").is_file()
    result = _read(report / "proposal.json")
    assert all(result["checks"].values())
    # Whisper medium is demonstrably worse than both finalists, so nothing is added to them.
    assert result["proposals"] == {
        finalist: {"remaining": [f"only {finalist}"], "reason": "accuracy"}
        for finalist in ("large-v3", "large-v3-turbo")
    }
    costs = variables["cost"]
    assert costs(f"{COHERE} and large-v3").memory_gb == 7.7
    assert costs("only large-v3").memory_gb == 3.4
    output = capsys.readouterr().out
    assert "FAIL" not in output
    # Words, any output, all clips: a lone full stop is output, but not a word.
    assert "pl 42/57/57, en 28/57/57" in output
    assert re.search(r"cohere-transcribe-2 and large-v3 +7\.70 +8\.10 +8\.40 +5\.20", output)
