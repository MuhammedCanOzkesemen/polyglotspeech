"""Recomputes the statements in docs/cohere-comparison-plan.md, section 8, from the stored run."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from polyglotspeech.eval.compare import BETTER, Run, compare_error_rates, load_run
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULT = RESULTS / "cohere-comparison-4bc1009d719e"
EXPERIMENT_B = RESULTS / "model-comparison-8662d1cd95b0"
COHERE, LARGE, TURBO = "cohere-transcribe-2", "large-v3", "large-v3-turbo"
SETS = ("pl-fleurs", "pl-mls", "pl-babble", "en-fleurs")


def _read(name: str) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((RESULT / name).read_text(encoding="utf-8"))
    return content


def _errors(utterance: dict[str, Any]) -> int:
    counts = utterance["words"]
    return int(counts["substitutions"] + counts["deletions"] + counts["insertions"])


def _capped(run: Run) -> Run:
    """No utterance counts for more errors than it has reference words."""
    utterances = []
    for utterance in run.utterances:
        length = utterance["words"]["reference_length"]
        errors = min(_errors(utterance), length)
        words = {
            "hits": length - errors,
            "substitutions": errors,
            "deletions": 0,
            "insertions": 0,
            "reference_length": length,
        }
        utterances.append({**utterance, "words": words})
    return Run(run.summary, utterances)


@pytest.mark.parametrize("name", [*SETS, "pl-fleurs-fp32"])
def test_stored_errors_of_cohere_follow_from_the_raw_transcripts(name: str) -> None:
    run = load_run(RESULT / name / COHERE)
    language = Language(name[:2])
    errors = length = 0
    for utterance in run.utterances:
        reference = normalize(utterance["reference"], language)
        counts = word_errors(reference, normalize(utterance["hypothesis"], language))
        errors += counts.errors
        length += counts.reference_length
    assert errors / length == pytest.approx(run.summary["metrics"]["wer"])


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("model", [LARGE, TURBO])
def test_whisper_wrote_the_same_text_as_in_experiment_b(name: str, model: str) -> None:
    runs = [load_run(root / name / model) for root in (RESULT, EXPERIMENT_B)]
    now, before = ([u["hypothesis"] for u in run.utterances] for run in runs)
    assert now == before


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("model", [LARGE, TURBO])
def test_cohere_is_better_on_every_set_even_if_loops_are_capped(name: str, model: str) -> None:
    whisper, cohere = (load_run(RESULT / name / m) for m in (model, COHERE))
    assert compare_error_rates(whisper, cohere).conclusion == BETTER
    assert compare_error_rates(_capped(whisper), _capped(cohere)).conclusion == BETTER


def test_one_loop_does_not_explain_the_gain_with_babble() -> None:
    whisper, cohere = (_capped(load_run(RESULT / "pl-babble" / m)) for m in (LARGE, COHERE))
    gain = compare_error_rates(whisper, cohere).difference.estimate * 100
    assert gain == pytest.approx(-16.44, abs=0.005)


@pytest.mark.parametrize("model", [LARGE, TURBO])
def test_cohere_is_better_for_each_of_the_four_mls_speakers(model: str) -> None:
    difference: dict[str, int] = defaultdict(int)
    whisper, cohere = (load_run(RESULT / "pl-mls" / m) for m in (model, COHERE))
    for theirs, ours in zip(whisper.utterances, cohere.utterances, strict=True):
        difference[str(ours["speaker_id"])] += _errors(ours) - _errors(theirs)
    assert len(difference) == 4
    assert all(value < 0 for value in difference.values())


def test_half_precision_costs_cohere_nothing_that_matters() -> None:
    half, full = (load_run(RESULT / n / COHERE) for n in ("pl-fleurs", "pl-fleurs-fp32"))
    wer = [run.summary["metrics"]["wer"] * 100 for run in (half, full)]
    assert abs(wer[0] - wer[1]) < 0.05


def test_cohere_stays_silent_when_nobody_speaks() -> None:
    clips = {
        language: [bool(clip["text"].strip()) for clip in result["outputs"]]
        for language, result in _read(f"nonspeech-{COHERE}.json")["languages"].items()
    }
    assert {language: (sum(c), len(c)) for language, c in clips.items()} == {
        "pl": (1, 57),
        "en": (0, 57),
    }


def test_the_second_model_doubles_the_memory() -> None:
    used = {
        system: _read(f"memory-{system}.json")["gpu_memory_gb"]["device_used"]
        for system in (f"{COHERE}-and-{LARGE}", f"{COHERE}-and-{TURBO}", f"only-{LARGE}")
    }
    assert used[f"{COHERE}-and-{LARGE}"] == pytest.approx(8.40, abs=0.005)
    assert used[f"{COHERE}-and-{TURBO}"] == pytest.approx(6.79, abs=0.005)
    assert used[f"only-{LARGE}"] == pytest.approx(3.86, abs=0.005)
