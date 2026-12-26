"""Rehearses notebooks/nano_training.ipynb without a GPU: only its programs are replaced."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "nano_training.ipynb"
TRAINING = ["polish_training_data", "training_independence", "sound", "labels", "train", "choose"]


@pytest.mark.parametrize(
    ("gpu", "broken", "chosen", "given", "met", "stages", "expected"),
    [
        ("Tesla T4", "", True, False, True, 7, "EVERY CRITERION IS MET"),
        ("Tesla T4", "", True, False, False, 7, "MISSED 1 commands\nNOT EVERY CRITERION IS MET"),
        ("Tesla T4", "", False, False, True, 6, "NO CANDIDATE IS BETTER THAN THE START"),
        ("Tesla T4", "labels", True, False, True, 4, "DO NOT USE THIS RESULT"),
        ("Tesla T4", "", True, True, True, 1, "EVERY CRITERION IS MET"),
        ("Tesla P100", "", True, False, True, 0, "DO NOT USE THIS RESULT"),
    ],
)
def test_every_way_ends_with_a_clear_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gpu: str,
    broken: str,
    chosen: bool,
    given: bool,
    met: bool,
    stages: int,
    expected: str,
) -> None:
    cells = [
        "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
        if cell["cell_type"] == "code"
    ]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    if given:
        folder = tmp_path / "input" / "earlier" / "nano-adapter"
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(b"weights")
    ran: list[str] = []

    def run(command: list[str], stdout: Any = None, **_: object) -> SimpleNamespace:
        script = Path(command[1])
        if script.parent.name == "scripts":
            assert (ROOT / "scripts" / script.name).is_file()
            assert "--rehearsal" not in command
            name = command[2] if script.stem == "nano_training" else script.stem
            ran.append(name)
            stdout.write(f"log of {name}\n")
            if name == broken:
                raise subprocess.CalledProcessError(1, command)
            if name == "choose" and chosen:
                Path(command[command.index("--adapter") + 1]).mkdir()
            if name == "nano_evaluation":
                result = {"met": {"1 commands": met}, "success": met}
                Path(command[4]).write_text(json.dumps(result), "utf-8")
        return SimpleNamespace(stdout=f"{gpu}\n" if command[0] == "nvidia-smi" else pinned[1])

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.chdir(tmp_path)
    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code

    whole = ["nano_evaluation"] if given else [*TRAINING, "nano_evaluation"]
    assert ran == whole[:stages]
    printed = capsys.readouterr().out
    assert expected in printed
    assert all(f"log of {name}" in printed for name in ran)  # shown, also after an error
    assert (tmp_path / "nano-training-report.zip").is_file()
