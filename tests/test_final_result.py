"""Recomputes the numbers of the final test in the README from the stored run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglotspeech.eval.compare import BETTER, compare_error_rates, load_run
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "final-test-da5dfc805eea"
COUNTS = {"pl": 758, "en": 647, "tr": 743}
NAMES = {"pl": "Polish", "en": "English", "tr": "Turkish"}
SYSTEMS = ("small", "large-v3", "product")


def test_the_stored_run_is_the_final_one() -> None:
    result = json.loads((RESULT / "result.json").read_text(encoding="utf-8"))
    assert result["final"] is True
    assert all(result["checks"].values())
    assert result["k1"] == dict.fromkeys(COUNTS, True)


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("language", COUNTS)
def test_stored_errors_follow_from_the_raw_transcripts(language: str, system: str) -> None:
    run = load_run(RESULT / language / system)
    assert run.summary["config"]["split"] == "test"
    assert [u["row_index"] for u in run.utterances] == list(range(COUNTS[language]))
    errors = length = 0
    for utterance in run.utterances:
        reference = normalize(utterance["reference"], Language(language))
        counts = word_errors(reference, normalize(utterance["hypothesis"], Language(language)))
        errors += counts.errors
        length += counts.reference_length
    assert errors / length == pytest.approx(run.summary["metrics"]["wer"])


@pytest.mark.parametrize("language", COUNTS)
def test_the_readme_shows_the_numbers_of_the_run(language: str) -> None:
    runs = {system: load_run(RESULT / language / system) for system in SYSTEMS}
    small, large, _ = (runs[s].summary["metrics"]["wer"] * 100 for s in SYSTEMS)
    found = compare_error_rates(runs["large-v3"], runs["product"])
    assert found.conclusion == BETTER
    ours, points = (
        [100 * value for value in (interval.estimate, interval.low, interval.high)]
        for interval in (found.candidate, found.difference)
    )
    row = (
        f"| {NAMES[language]} | {COUNTS[language]} | {small:.2f}% | {large:.2f}% "
        f"| **{ours[0]:.2f}%**<br>{ours[1]:.2f} to {ours[2]:.2f} "
        f"| {points[0]:.2f}<br>{points[1]:.2f} to {points[2]:.2f} |"
    )
    assert row in (ROOT / "README.md").read_text(encoding="utf-8")
