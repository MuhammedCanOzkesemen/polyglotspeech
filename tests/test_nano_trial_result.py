"""The GPU trial of the owner: the limits and hours follow from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = (ROOT / "docs/nano-finetuning-preparation.md").read_text("utf-8")


def test_every_limit_was_met(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    trial = pytest.importorskip("finetuning_trial")
    file = ROOT / "results/nano-trial-70f2e57/result.json"
    result: dict[str, Any] = json.loads(file.read_text("utf-8"))
    assert result["device"] == "Tesla T4"
    assert result["commit"].startswith("70f2e57")
    assert trial.project(result) == result["projected_hours"]
    assert trial.judge(result) == result["limits"]
    assert all(result["limits"].values())
    for size in result["training"]["sizes"].values():
        assert f"{size['peak_gb']} GB" in DOCUMENT
        assert f"{size['speech_seconds_per_second']:.0f} s" in DOCUMENT
    assert f"{result['projected_hours']['together']} hours" in DOCUMENT
