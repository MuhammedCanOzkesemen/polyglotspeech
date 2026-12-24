from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from polyglotspeech.eval.compare import ComparisonError, Run
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.robust_choice import (
    BETTER,
    CHALLENGER,
    DEFAULT,
    LOSS_RULED_OUT,
    LOSS_SHOWN,
    MAX_LOSS_DIFFICULT,
    NOT_DECIDED,
    NOT_USEFUL,
    OPEN,
    USEFUL,
    Difference,
    judge,
    propose_detection,
    propose_model,
    propose_system,
    verdict,
)

_WORDS = "one two three four five six seven eight nine ten"
_CONFIG = {"language": "en", "model": {"repo_id": "a", "revision": "b"}, "decoding": {}}


def make_run(hypotheses: Sequence[str], reference: str = _WORDS, **fields: Any) -> Run:
    utterances = []
    for row, text in enumerate(hypotheses):
        counts = word_errors(reference, text)
        utterances.append(
            {
                "row_index": row,
                "sample_id": row,
                "duration_seconds": 3.0,
                "long_form": False,
                "hypothesis": text,
                "reference_normalized": reference,
                "hypothesis_normalized": text,
                "words": {
                    "substitutions": counts.substitutions,
                    "deletions": counts.deletions,
                    "insertions": counts.insertions,
                    "reference_length": counts.reference_length,
                },
                **fields,
            }
        )
    return Run({"config": _CONFIG}, utterances)


def _wrong(count: int) -> str:
    """The reference with some wrong words at its end."""
    words = _WORDS.split()
    return " ".join(words[: len(words) - count] + [f"x{chr(97 + i)}" for i in range(count)])


@pytest.mark.parametrize(
    ("low", "high", "strict_high", "expected"),
    [
        (-0.03, -0.01, -0.005, BETTER),
        (-0.03, -0.001, 0.002, LOSS_RULED_OUT),  # better at 95%, but not at 99%
        (0.002, 0.019, 0.022, LOSS_RULED_OUT),  # a real but acceptable loss
        (0.001, 0.03, 0.04, LOSS_SHOWN),
        (-0.01, 0.04, 0.05, NOT_DECIDED),  # contains 0, which is not proof of no loss
    ],
)
def test_the_four_results(low: float, high: float, strict_high: float, expected: str) -> None:
    difference = Difference((low + high) / 2, (low, high), (low - 0.01, strict_high))
    assert verdict(difference, MAX_LOSS_DIFFICULT) == expected


def test_versions_of_an_utterance_are_pooled_and_stay_together() -> None:
    good, bad = make_run([_wrong(1)] * 30), make_run([_wrong(3)] * 30)
    report = judge({"noise": (bad, good), "room": (bad, good)}, MAX_LOSS_DIFFICULT)
    assert report["verdict"] == BETTER
    assert report["baseline"]["utterances"] == 60
    assert report["difference"]["estimate"] == pytest.approx(-0.2)
    assert set(report["versions"]) == {"noise", "room"}
    # 15 utterances in two versions are 15 groups, not 30.
    few = make_run([_wrong(1)] * 15)
    with pytest.raises(ComparisonError, match="Only 15"):
        judge({"noise": (few, few), "room": (few, few)}, MAX_LOSS_DIFFICULT)


def test_one_long_loop_cannot_hide_the_difference_but_loops_have_their_own_limit() -> None:
    baseline = make_run([_wrong(2)] * 40)
    once = make_run(["no " * 400, *[_wrong(1)] * 39])
    report = judge({"noise": (baseline, once)}, MAX_LOSS_DIFFICULT)
    assert report["candidate"]["wer"] > 1 > report["candidate"]["capped_wer"]
    assert report["difference"]["estimate"] < 0
    assert report["more_loops"] == pytest.approx(1 / 40)
    assert report["verdict"] == LOSS_SHOWN


def test_digits_against_spelled_numbers_do_not_decide() -> None:
    baseline = make_run([_WORDS] * 60)
    digits = make_run(["1 2 3 four five six seven eight nine ten"] * 30 + [_WORDS] * 30)
    report = judge({"table": (baseline, digits)}, MAX_LOSS_DIFFICULT)
    assert report["difference"]["interval_95"][0] > 0
    assert report["difference_without_digits"]["estimate"] == 0
    assert report["utterances_with_digits"] == 30
    assert report["verdict"] == NOT_DECIDED


def test_short_segments_and_groups_are_reported_separately() -> None:
    first = make_run([_wrong(1)] * 30, group="Irish")
    second = make_run([_wrong(1)] * 30, group="Irish")
    for run in (first, second):
        run.utterances[0]["group"] = "Dutch"  # 10 words are too few for a rate
        run.utterances[1]["duration_seconds"] = 0.5
    report = judge({"edacc": (first, second)}, MAX_LOSS_DIFFICULT)
    assert report["baseline"]["utterances"] == 29
    assert report["under_one_second"]["candidate"]["utterances"] == 1
    assert report["groups"] == {
        "Irish": {"reference_words": 280, "baseline": 0.1, "candidate": 0.1}
    }
    assert report["verdict"] == LOSS_RULED_OUT


def test_lost_beginnings_are_counted() -> None:
    late = "four five six seven eight nine ten"
    run = make_run([late, "x two three four five six seven eight nine ten", ""] * 10)
    report = judge({"clean": (run, run)}, MAX_LOSS_DIFFICULT)
    assert report["baseline"]["beginnings_lost"] == 20  # an empty text has lost it too
    assert report["baseline"]["empty"] == 10


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        ((LOSS_RULED_OUT, LOSS_RULED_OUT), DEFAULT),  # equal is no reason to change
        ((BETTER, LOSS_RULED_OUT), CHALLENGER),
        ((BETTER, NOT_DECIDED), OPEN),
        ((BETTER, LOSS_SHOWN), OPEN),
        ((LOSS_SHOWN, NOT_DECIDED), DEFAULT),
    ],
)
def test_the_challenger_needs_an_advantage_and_no_possible_loss(
    verdicts: tuple[str, ...], expected: str
) -> None:
    assert propose_model({str(i): value for i, value in enumerate(verdicts)}) == expected


@pytest.mark.parametrize(
    ("confidences", "language_check", "expected"),
    [
        ([USEFUL, USEFUL, NOT_USEFUL, NOT_DECIDED], True, "B"),
        ([USEFUL, NOT_USEFUL, NOT_USEFUL, NOT_USEFUL], False, "A"),
        ([USEFUL, NOT_DECIDED, NOT_DECIDED, NOT_DECIDED], True, "A"),
        ([USEFUL, NOT_DECIDED, NOT_DECIDED, NOT_DECIDED], False, "B"),
    ],
)
def test_speed_wins_only_if_nothing_useful_is_lost(
    confidences: list[str], language_check: bool, expected: str
) -> None:
    assert propose_system({"A": True, "B": True}, confidences, language_check) == expected


def test_a_system_that_misses_a_limit_is_not_proposed() -> None:
    useful, useless = [USEFUL] * 4, [NOT_USEFUL] * 4
    assert propose_system({"A": True, "B": False}, useful, language_check=False) == "A"
    assert propose_system({"A": False, "B": True}, useless, language_check=True) == "B"
    assert propose_system({"A": False, "B": False}, useful, language_check=True) is None


@pytest.mark.parametrize(
    ("leveled", "gate", "none", "comparison", "expected"),
    [
        (True, True, False, "default", "leveled"),
        (True, True, False, "open", "leveled"),
        (True, True, True, "challenger", "gate"),
        (False, True, True, "challenger", "gate"),
        (True, False, True, "challenger", "leveled"),
        (False, False, True, "default", "none"),
        (False, False, False, "default", "not decided"),
    ],
)
def test_the_choice_of_the_voice_detection(
    leveled: bool, gate: bool, none: bool, comparison: str, expected: str
) -> None:
    passed = {"leveled": leveled, "gate": gate, "none": none}
    assert propose_detection(passed, comparison) == expected
