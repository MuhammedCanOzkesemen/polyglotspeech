"""Run outcome decision and summary; no PyTorch needed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polyglotspeech.train import runner


@pytest.mark.parametrize(
    ("best_checkpoint", "best_wer", "step0_wer", "expected"),
    [
        ("checkpoint-50", 0.15, 0.17, runner.IMPROVED),
        ("checkpoint-50", 0.17, 0.17, runner.NOT_IMPROVED),  # a tie is no improvement
        ("checkpoint-50", 0.19, 0.17, runner.NOT_IMPROVED),
        # Without both numbers nothing is compared, and nothing counts as an improvement.
        ("checkpoint-50", 0.15, None, runner.NOT_COMPARED),
        (None, None, 0.17, runner.NOT_COMPARED),
        ("checkpoint-50", None, 0.17, runner.NOT_COMPARED),
    ],
)
def test_run_outcome(
    best_checkpoint: str | None, best_wer: float | None, step0_wer: float | None, expected: str
) -> None:
    assert runner.run_outcome(best_checkpoint, best_wer, step0_wer) == expected


def test_step_zero_wer_reads_the_untrained_evaluation() -> None:
    history: list[dict[str, Any]] = [
        {"step": 0, "eval_wer": 0.17},
        {"step": 10, "loss": 0.5},
        {"step": 50, "eval_wer": 0.15},
    ]
    assert runner.step_zero_wer(history) == pytest.approx(0.17)
    assert runner.step_zero_wer(history[1:]) is None


@pytest.mark.parametrize(
    ("outcome", "step0_wer", "start"),
    [
        (
            runner.IMPROVED,
            0.17,
            "Best adapter checkpoint-50, validation WER 15.00% (step 0: 17.00%)",
        ),
        (runner.NOT_IMPROVED, 0.14, "No checkpoint improved on step 0 (step 0: 14.00%"),
        (runner.NOT_COMPARED, None, "Not compared with step 0 (step 0: n/a"),
    ],
)
def test_describe_outcome(
    tmp_path: Path, outcome: str, step0_wer: float | None, start: str
) -> None:
    run_info = tmp_path / runner.RUN_INFO_FILE
    info = {
        "outcome": outcome,
        "step0_wer": step0_wer,
        "best_checkpoint": "checkpoint-50",
        "best_metric_wer": 0.15,
    }
    run_info.write_text(json.dumps(info), encoding="utf-8")
    text = runner.describe_outcome(run_info)
    assert text.startswith(start)
    assert text.endswith("adapter saved")
    assert ("no adapter" in text) is (outcome != runner.IMPROVED)
