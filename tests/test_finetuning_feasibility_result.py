"""The decision in docs/polish-finetuning-feasibility.md follows from the stored numbers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/finetuning-feasibility-0e13bff"
DOCUMENT = (ROOT / "docs/polish-finetuning-feasibility.md").read_text("utf-8")


def test_both_rules_for_the_small_model_hold() -> None:
    models = json.loads((RESULTS / "models.json").read_text("utf-8"))
    commands = models["commands"]
    assert commands["nano"]["wer"] >= 1.3 * commands["2B"]["wer"]
    assert commands["nano_minus_2B"][0] > 0
    times = [commands[name]["seconds_median_95"][0] for name in ("nano", "2B")]
    assert times[0] <= 0.4 * times[1]

    prepared = models["commands, prepared"]
    small = {name: row for name, row in prepared.items() if name.startswith("nano")}
    best = min(small, key=lambda name: small[name]["wer"])
    assert best == "nano, both"
    assert small[best]["wer"] >= 1.3 * prepared["2B, product"]["wer"]
    assert small[best]["minus_2B_product"][0] > 0
    for row in prepared.values():
        assert str(row["wer"]) in DOCUMENT


def test_the_document_names_the_measured_data() -> None:
    data = json.loads((RESULTS / "data.json").read_text("utf-8"))
    assert f"{data['selected']['one_to_three_words']:,} recordings" in DOCUMENT
    assert f"{data['selected']['hours']:.1f} h after our filter" in DOCUMENT
    assert f"{data['assistant_texts']['different_and_not_in_validation']:,} texts" in DOCUMENT
    never = [word for word, count in data["all"]["command_words"].items() if count == 0]
    assert {"włącz", "usuń", "ustaw", "odtwórz"} <= set(never)
