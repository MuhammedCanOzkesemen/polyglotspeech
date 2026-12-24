from __future__ import annotations

from collections.abc import Sequence

import pytest

from polyglotspeech.eval.compare import Run
from polyglotspeech.eval.flags import confidence_value
from polyglotspeech.eval.robust_choice import NOT_DECIDED, NOT_USEFUL, USEFUL
from tests.test_robust_choice import _WORDS, _wrong, make_run

_GOOD, _BAD = _WORDS, _wrong(5)


def _run(confidences: Sequence[tuple[str, float | None]]) -> Run:
    run = make_run([text for text, _ in confidences])
    for utterance, (_, confidence) in zip(run.utterances, confidences, strict=True):
        utterance["confidence"] = confidence
    config = {**run.summary["config"], "engine": "transformers"}
    return Run({"config": config}, run.utterances)


def test_a_confidence_that_separates_bad_texts_is_useful() -> None:
    good = [(_GOOD, 0.9 + i / 1000) for i in range(80)]
    result = confidence_value([_run([*good, *[(_BAD, 0.4)] * 60])])
    assert result["conclusion"] == USEFUL
    assert result["bad_texts"] == {"texts": 30, "checks": 0.0, "with_confidence": 1.0}
    assert result["false_alarms_added"] <= 0.075
    assert 0.9 <= result["threshold"] < 0.91


def test_a_confidence_that_does_not_depend_on_the_text_is_not_useful() -> None:
    texts = [(text, 0.5 + i / 1000) for i in range(100) for text in (_GOOD, _GOOD, _BAD, _BAD)]
    assert confidence_value([_run(texts)])["conclusion"] == NOT_USEFUL


def test_what_the_checks_already_find_is_not_credited_to_the_confidence() -> None:
    loop = "no " * 10
    result = confidence_value([_run([*[(_GOOD, 0.9)] * 80, *[(loop.strip(), 0.1)] * 60])])
    assert result["bad_texts"]["checks"] == 1.0
    assert result["extra_found"] == 0.0
    assert result["conclusion"] == NOT_USEFUL


def test_few_bad_texts_decide_nothing() -> None:
    result = confidence_value([_run([*[(_GOOD, 0.9)] * 80, *[(_BAD, 0.1)] * 10])])
    assert result["conclusion"] == NOT_DECIDED
    assert confidence_value([_run([(_GOOD, 0.9)] * 4)])["conclusion"] == NOT_DECIDED


def test_a_missing_text_is_noticed_without_a_confidence() -> None:
    result = confidence_value([_run([*[(_GOOD, 0.9)] * 80, *[("", None)] * 60])])
    assert result["bad_texts"]["checks"] == 1.0


def test_unusable_runs_are_refused() -> None:
    with pytest.raises(ValueError, match="no confidences"):
        confidence_value([_run([(_GOOD, None)] * 4)])
    other = _run([(_GOOD, 0.9)] * 4)
    other.summary["config"]["language"] = "pl"
    with pytest.raises(ValueError, match="one model"):
        confidence_value([_run([(_GOOD, 0.9)] * 4), other])
