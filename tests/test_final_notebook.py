"""Rehearses notebooks/final_test.ipynb without a GPU, and without the test split.

The notebook's own code and ``polyglotspeech compare`` are real. Stored validation runs of
experiment B play the results; those of large-v3-turbo play the product.
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.eval import compare

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "results" / "model-comparison-8662d1cd95b0"
COUNTS = {"pl": 758, "en": 647, "tr": 743}


class _Player:
    """Answers the commands of the notebook, and remembers which data they asked for."""

    def __init__(self, commit: str) -> None:
        self.commit = commit
        self.splits: list[str] = []

    def run(self, command: list[str], **options: object) -> SimpleNamespace:
        if command[1:3] == ["-m", "polyglotspeech"]:
            self._play(command[3:])
        return SimpleNamespace(stdout=self.commit + "\n")

    def _play(self, arguments: list[str]) -> None:
        args = cli._build_parser().parse_args(arguments)  # the real parser checks the command
        if args.command == "compare":
            assert cli.main(arguments) == cli.EXIT_OK
            return
        assert args.command == "eval"
        assert args.final_test == (args.split.value == "test")
        self.splits.append(args.split.value)
        actor = "large-v3-turbo" if args.voice_detection else args.model
        stored = STORED / f"{args.lang.value}-fleurs" / actor
        summary: dict[str, Any] = json.loads((stored / "summary.json").read_text("utf-8"))
        summary["config"] |= {"split": args.split.value, "voice_detection": args.voice_detection}
        summary["environment"]["installed_commit"] = self.commit
        summary["metrics"]["num_utterances"] = args.limit or COUNTS[args.lang.value]
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        # Only as many as the notebook asks for: the comparison refuses too few of them.
        lines = (stored / "utterances.jsonl").read_text("utf-8").split("\n")
        (args.output_dir / "utterances.jsonl").write_text(
            "\n".join(lines[: args.limit]), encoding="utf-8"
        )


@pytest.mark.parametrize("final", [False, True])
def test_the_notebook_runs_from_the_first_to_the_last_cell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    final: bool,
) -> None:
    notebook = json.loads((ROOT / "notebooks" / "final_test.ipynb").read_text("utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    assert "\nFINAL = False\n" in cells[0]  # nobody opens the test split by accident
    if final:
        cells[0] = cells[0].replace("\nFINAL = False\n", "\nFINAL = True\n")
    player = _Player(pinned[1])
    monkeypatch.setattr(subprocess, "run", player.run)
    monkeypatch.chdir(tmp_path)
    fast = partial(compare.compare_error_rates, replicates=200)
    monkeypatch.setattr(compare, "compare_error_rates", fast)

    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own notebook

    assert player.splits == ["validation"] * 9 + ["test"] * 9 * final
    report = tmp_path / ("final-test-report" if final else "final-rehearsal-report")
    assert report.with_suffix(".zip").is_file()
    result = json.loads((report / "result.json").read_text("utf-8"))
    assert result["final"] is final
    assert all(result["checks"].values())
    wer = result["wer"]
    assert wer["pl"]["product"] == pytest.approx(0.0551, abs=1e-4)
    # Without any tolerance: the turbo model is a little worse than large-v3.
    assert result["k1"] == {x: wer[x]["product"] <= wer[x]["large-v3"] for x in COUNTS}
    output = capsys.readouterr().out
    assert ("K1 pl MISSED" in output) is final
    assert ("these numbers mean nothing" in output) is not final
