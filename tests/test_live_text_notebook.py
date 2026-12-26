"""Rehearses notebooks/live_text_product.ipynb without a GPU: only its programs are replaced."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "live_text_product.ipynb"
LIMIT = "extra wait, median at most 0.5 s"


class _Server:
    """The product: it starts at once, or stops with an error."""

    stopped = 0

    def __init__(self, command: list[str], ready: bool, stdout: Any) -> None:
        assert command[2:] == [
            *("polyglotspeech", "serve"),
            *("--route", "pl=cohere-transcribe-2", "--live", "pl"),
        ]
        self.ready = ready
        stdout.write("Ready: http://127.0.0.1:8000/" if ready else "error: no connection")

    def poll(self) -> int | None:
        return None if self.ready else 1

    def terminate(self) -> None:
        type(self).stopped += 1

    def wait(self, timeout: float) -> None:
        assert timeout


def _run(monkeypatch: pytest.MonkeyPatch, folder: Path, ready: bool, met: bool) -> None:
    cells = [
        "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
        if cell["cell_type"] == "code"
    ]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None

    def run(command: list[str], **_: object) -> SimpleNamespace:
        if command[1].endswith("check_live.py"):
            result = {"recordings": int(command[3]), "limits": {LIMIT: met}}
            Path(command[2]).write_text(json.dumps(result), "utf-8")
        return SimpleNamespace(stdout="Tesla T4\n" if command[0] == "nvidia-smi" else pinned[1])

    def start(command: list[str], stdout: Any, **_: object) -> _Server:
        return _Server(command, ready, stdout)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.chdir(folder)
    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code


@pytest.mark.parametrize(
    ("ready", "met", "expected"),
    [
        (True, True, "EVERY LIMIT IS MET"),
        (True, False, f"MISSED {LIMIT}\nNOT EVERY LIMIT IS MET"),
        (False, True, "DO NOT USE THIS RESULT"),
    ],
)
def test_the_last_lines_say_what_was_found(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ready: bool,
    met: bool,
    expected: str,
) -> None:
    before = _Server.stopped
    _run(monkeypatch, tmp_path, ready, met)
    assert expected in capsys.readouterr().out
    assert _Server.stopped == before + 1  # the product never stays behind
    assert (tmp_path / "live-text-product-report.zip").is_file()
