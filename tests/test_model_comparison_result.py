"""Recomputes the statements in docs/model-comparison-plan.md, section 8, from the stored run."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from polyglotspeech.eval.compare import INCONCLUSIVE, WORSE, Run, compare_error_rates, load_run
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.selection import ACCURACY, MAX_POSSIBLE_LOSS, Cost, Gain, propose
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

RESULT = Path(__file__).resolve().parents[1] / "results" / "model-comparison-8662d1cd95b0"
LARGE, TURBO = "large-v3", "large-v3-turbo"


def _without(run: Run, row: int) -> Run:
    return Run(run.summary, [u for u in run.utterances if u["row_index"] != row])


@pytest.mark.parametrize("name", MAX_POSSIBLE_LOSS)
@pytest.mark.parametrize("model", [LARGE, TURBO])
def test_stored_errors_follow_from_the_raw_transcripts(name: str, model: str) -> None:
    run = load_run(RESULT / name / model)
    language = Language(name[:2])
    errors = length = 0
    for utterance in run.utterances:
        reference = normalize(utterance["reference"], language)
        counts = word_errors(reference, normalize(utterance["hypothesis"], language))
        errors += counts.substitutions + counts.deletions + counts.insertions
        length += counts.reference_length
    assert errors / length == pytest.approx(run.summary["metrics"]["wer"])


@pytest.mark.parametrize(
    ("name", "row", "conclusion", "without_row", "points"),
    [("pl-babble", 59, INCONCLUSIVE, WORSE, 3.98), ("pl-mls", 91, WORSE, None, 0.34)],
)
def test_one_utterance_dominates_a_difference(
    name: str, row: int, conclusion: str, without_row: str | None, points: float
) -> None:
    large, turbo = (load_run(RESULT / name / model) for model in (LARGE, TURBO))
    assert compare_error_rates(large, turbo).conclusion == conclusion

    rest = compare_error_rates(_without(large, row), _without(turbo, row))

    assert rest.difference.estimate * 100 == pytest.approx(points, abs=0.005)
    # On MLS the interval then ends almost exactly at 0, so no conclusion is claimed.
    assert without_row in (None, rest.conclusion)


def test_the_proposal_does_not_depend_on_mls() -> None:
    models = (LARGE, TURBO, "medium")
    costs = {}
    for model in models:
        bench = json.loads((RESULT / f"bench-{model}-batch1.json").read_text(encoding="utf-8"))
        latency = bench["speed"]["batch_latency_seconds"]["p50"]
        costs[model] = Cost(latency, bench["peak_gpu_memory_gb"])
    gains = {}
    for ours, theirs in ((LARGE, "medium"), (TURBO, "medium"), (TURBO, LARGE)):
        gains[ours, theirs] = {
            name: Gain.from_report(
                json.loads(
                    (RESULT / f"compare-{name}-{ours}-vs-{theirs}.json").read_text(encoding="utf-8")
                )
            )
            for name in MAX_POSSIBLE_LOSS
        }
    assert propose(gains, costs).reason == ACCURACY

    pair = gains[TURBO, LARGE]
    pair["pl-mls"] = replace(pair["pl-mls"], demonstrated=False)

    proposal = propose(gains, costs)
    assert (proposal.remaining, proposal.reason) == ((LARGE,), ACCURACY)


@pytest.mark.parametrize("model", [LARGE, TURBO, "medium", "small"])
def test_no_model_ever_stayed_silent_in_any_language(model: str) -> None:
    report = json.loads((RESULT / f"nonspeech-{model}.json").read_text(encoding="utf-8"))
    for result in report["languages"].values():
        assert len(result["outputs"]) == 57
        assert all(clip["text"].strip() for clip in result["outputs"])
