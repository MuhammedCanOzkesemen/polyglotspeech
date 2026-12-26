"""Rehearses notebooks/nano_trial.ipynb without a GPU: only its programs are replaced."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "nano_trial.ipynb"
LIMIT = "memory at most 13 GB"


@pytest.mark.parametrize(
    ("gpu", "works", "met", "expected"),
    [
        ("Tesla T4", True, True, "EVERY LIMIT IS MET"),
        ("Tesla T4", True, False, f"MISSED {LIMIT}\nNOT EVERY LIMIT IS MET"),
        ("Tesla T4", False, True, "DO NOT USE THIS RESULT"),
        ("Tesla P100", True, True, "DO NOT USE THIS RESULT"),
    ],
)
def test_the_last_lines_say_what_was_found(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gpu: str,
    works: bool,
    met: bool,
    expected: str,
) -> None:
    cells = [
        "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
        if cell["cell_type"] == "code"
    ]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None

    def run(command: list[str], stdout: Any = None, **_: object) -> SimpleNamespace:
        if command[1].endswith("finetuning_trial.py"):
            assert "--rehearsal" not in command
            stdout.write("by heart {}\n")
            if not works:
                raise subprocess.CalledProcessError(1, command)
            result = {"limits": {LIMIT: met}, "projected_hours": {"together": 3.0}, "minutes": 20}
            Path(command[2]).write_text(json.dumps(result), "utf-8")
        return SimpleNamespace(stdout=f"{gpu}\n" if command[0] == "nvidia-smi" else pinned[1])

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(tmp_path)
    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code

    printed = capsys.readouterr().out
    assert expected in printed
    assert "by heart" in printed  # the log is shown, also after an error
    assert (tmp_path / "nano-trial-report.zip").is_file()
