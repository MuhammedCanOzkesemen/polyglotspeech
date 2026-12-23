from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.eval.engine_choice import (
    SystemCost,
    accuracy_checks,
    is_worthwhile,
    propose_system,
)
from polyglotspeech.eval.system import (
    LONG,
    MIDDLE,
    SHORT,
    Request,
    Timing,
    alternate,
    band_of,
    choose_by_length,
    lower_confidence_share,
    serve,
    summarize_waiting,
    wrong_language_report,
)
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import Segment, SpeechPipeline, SpeechSettings

PL, TR = Language.POLISH, Language.TURKISH


class _AllSpeech:
    settings = SpeechSettings()

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        return [Segment(0, audio.size)]


class _Echo:
    """Answers with a text and a confidence that depend on the length of the audio."""

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        long = audios[0].size > 16_000
        return [Hypothesis("tak tak tak tak tak tak" if long else "tak", 0.4 if long else 0.9)]


def _request(seconds: float, language: Language = PL) -> Request:
    return Request.from_audio(np.zeros(round(seconds * 16_000), dtype=np.float32), language)


def test_lengths_are_balanced_as_far_as_the_data_allow() -> None:
    seconds = [3.0] * 4 + [10.0] * 60 + [20.0] * 30

    chosen = choose_by_length(seconds, 50)

    assert Counter(band_of(seconds[i]) for i in chosen) == {SHORT: 4, MIDDLE: 30, LONG: 16}
    assert len(set(chosen)) == 50
    assert chosen == sorted(chosen)
    assert max(chosen) >= 90  # spread over the data, not only its beginning


def test_few_recordings_are_all_used_once() -> None:
    assert choose_by_length([3.0, 10.0], 50) == [0, 1]
    assert choose_by_length([], 50) == []


@pytest.mark.parametrize(
    ("seconds", "band"), [(4.9, SHORT), (5.0, MIDDLE), (15.0, LONG), (30.0, LONG)]
)
def test_the_limits_of_the_length_groups(seconds: float, band: str) -> None:
    assert band_of(seconds) == band


def test_languages_alternate() -> None:
    polish, turkish = [_request(1)] * 3, [_request(1, TR)] * 2
    assert [r.language for r in alternate([polish, turkish])] == [PL, TR, PL, TR, PL]


@pytest.mark.parametrize("users", [1, 3])
def test_every_request_is_answered_and_timed(users: int) -> None:
    pipeline = SpeechPipeline(_Echo(), _AllSpeech())
    requests = [_request(0.5), _request(2, TR)]

    timings = serve(pipeline, requests, users, repeats=2)

    assert [(t.language, t.audio_seconds) for t in timings] == [(PL, 0.5), (TR, 2.0)] * 2
    assert all(t.seconds >= sum(t.stage_seconds.values()) > 0 for t in timings)
    with pytest.raises(ValueError, match="positive"):
        serve(pipeline, requests, users=0)


def _timings(language: Language, *seconds: float) -> list[Timing]:
    return [Timing(language, 3.0, value, {"transcribe": value / 2}) for value in seconds]


def test_waiting_times_are_reported_per_language() -> None:
    report = summarize_waiting(_timings(PL, 1.2, 1.2) + _timings(TR, 2.0, 2.0))

    assert (report["pl"]["p50"], report["tr"]["p50"]) == (1.2, 2.0)
    assert report["pl"]["by_length"] == {SHORT: {"requests": 2, "p50": 1.2, "p95": 1.2, "max": 1.2}}
    assert report["pl"]["mean_stage_seconds"] == {"transcribe": 0.6}
    # Hands-free adds the half second in which the system notices the end of speech.
    assert report["pl"]["within_limits"] == {"record button": True, "hands-free": False}
    assert report["tr"]["within_limits"] == {"record button": False, "hands-free": False}


def test_confidences_can_separate_two_languages() -> None:
    assert lower_confidence_share([0.1, 0.2], [0.8, 0.9]) == 1
    assert lower_confidence_share([0.5], [0.5]) == 0.5
    assert lower_confidence_share([], [0.5]) is None


def test_a_wrong_language_is_compared_with_the_right_one() -> None:
    pipeline = SpeechPipeline(_Echo(), _AllSpeech())
    right, wrong = [_request(1).recording] * 2, [_request(1.5).recording]

    report = wrong_language_report(pipeline, PL, right, wrong)

    assert report["selected"] == "pl"
    assert (report["right"]["clips"], report["right"]["clips_with_warning"]) == (2, 0)
    assert (report["wrong"]["clips"], report["wrong"]["clips_with_warning"]) == (1, 1)
    assert report["wrong"]["outputs"][0]["confidence"] == 0.4
    assert "repetition" in report["wrong"]["outputs"][0]["warnings"]
    assert report["lower_confidence_share"] == 1


@pytest.mark.parametrize(
    ("high", "loops", "expected"),
    [(0.005, [1], (True, True)), (0.0051, [1], (False, True)), (0.0, [1, 2], (True, False))],
)
def test_an_engine_must_keep_the_accuracy(
    high: float, loops: list[int], expected: tuple[bool, bool]
) -> None:
    report = {
        "wer": {"difference": {"estimate": 0.0, "low": -0.001, "high": high}},
        "errors": {
            "baseline": {"decoding_failures": {"repetition": [7]}},
            "candidate": {"decoding_failures": {"repetition": loops}},
        },
    }
    assert tuple(accuracy_checks(report).values()) == expected


def _cost(seconds: float, memory: float) -> SystemCost:
    return SystemCost({"pl": 0.5, "tr": seconds}, memory)


def test_a_change_must_save_enough_without_a_new_cost() -> None:
    current = _cost(1.0, 8.0)
    assert is_worthwhile(_cost(0.85, 8.0), current)
    assert not is_worthwhile(_cost(0.86, 8.0), current)
    assert is_worthwhile(_cost(1.0, 5.6), current)
    assert not is_worthwhile(_cost(1.2, 5.0), current)  # smaller, but noticeably slower


def test_the_preferred_system_stays_unless_another_one_is_worthwhile() -> None:
    costs = {"one": _cost(1.0, 8.0), "fast": _cost(0.8, 8.0), "faster": _cost(0.75, 8.0)}
    everything = dict.fromkeys(costs, True)

    assert propose_system(costs, everything) == "fast"  # "faster" saves only 6% more
    assert propose_system(costs, everything | {"fast": False}) == "faster"
    assert propose_system(costs, dict.fromkeys(costs, False)) is None
