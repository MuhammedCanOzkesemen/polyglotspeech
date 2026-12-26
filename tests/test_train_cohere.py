"""What a training step of Nano gets, and what the trial and the label study decide."""

from __future__ import annotations

import copy
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from polyglotspeech.languages import Language
from polyglotspeech.train.cohere import training_inputs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class _Processor:
    """Returns what it was given."""

    def apply_transcription_request(self, audios: list[Any], **request: Any) -> list[str]:
        assert request == {"language": "pl", "transcript_mode": "verbatim", "tokenize": False}
        return ["<|pl|>"] * len(audios)

    def __call__(self, **inputs: Any) -> dict[str, Any]:
        return inputs


def _sound(seconds: float) -> Any:
    return np.zeros(int(seconds * 16_000), dtype=np.float32)


def test_the_prompt_of_use_is_followed_by_the_text() -> None:
    sounds = [_sound(1), _sound(2)]
    inputs = training_inputs(_Processor(), sounds, ["Tak.", " Nie. "], Language.POLISH)
    assert inputs["text"] == ["<|pl|>Tak.<|endoftext|>", "<|pl|>Nie.<|endoftext|>"]
    assert inputs["output_labels"] is True
    assert [audio.size for audio in inputs["audio"]] == [16_000, 32_000]


@pytest.mark.parametrize(
    ("seconds", "texts", "problem"),
    [(31, ["Tak."], "longer"), (1, [" "], "no text"), (1, [], "0 texts")],
)
def test_unusable_recordings_are_refused(seconds: float, texts: list[str], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        training_inputs(_Processor(), [_sound(seconds)], texts, Language.POLISH)


def _script(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = pytest.importorskip(name)
    assert isinstance(module, ModuleType)
    return module


def _trial() -> dict[str, Any]:
    size = {"peak_gb": 5.0, "speech_seconds_per_second": 100.0, "losses": [2.0, 1.5], "skipped": 1}
    return {
        "training": {
            "sizes": {"16 x 3 s": size, "8 x 12 s": copy.deepcopy(size)},
            "by_heart": {"recordings": 8, "loss": [2.0, 0.1], "right": 7},
            "original_difference": 0.0,
            "statistics_unchanged": True,
            "merged_difference": 0.001,
            "merged_same_texts": True,
        },
        "labels": {"speech_seconds_per_second": {"short": 10.0, "long": 10.0}, "peak_gb": 5.0},
        "projected_hours": {"together": 3.0},
    }


@pytest.mark.parametrize(
    ("path", "value", "missed"),
    [
        ((), None, None),
        (("training", "sizes", "8 x 12 s", "peak_gb"), 13.5, "memory"),
        (("labels", "peak_gb"), 13.5, "memory"),
        (("training", "sizes", "16 x 3 s", "losses"), [2.0, float("nan")], "losses"),
        (("training", "sizes", "16 x 3 s", "skipped"), 4, "losses"),
        (("training", "by_heart", "right"), 6, "learns"),
        (("training", "by_heart", "loss"), [2.0, 0.3], "learns"),
        (("training", "merged_same_texts"), False, "merged"),
        (("training", "merged_difference"), 0.06, "merged"),
        (("training", "original_difference"), 0.01, "original"),
        (("training", "statistics_unchanged"), False, "original"),
        (("projected_hours", "together"), 10.5, "labels and training"),
    ],
)
def test_every_limit_of_the_trial_can_fail(
    monkeypatch: pytest.MonkeyPatch, path: tuple[str, ...], value: Any, missed: str | None
) -> None:
    pytest.importorskip("torch")
    result = _trial()
    place = result
    for key in path[:-1]:
        place = place[key]
    if path:
        place[path[-1]] = value
    limits = _script(monkeypatch, "finetuning_trial").judge(result)
    failed = [name for name, met in limits.items() if not met]
    assert len(failed) == (missed is not None)
    assert all(name.startswith(str(missed)) for name in failed)


def test_hours_follow_from_the_measured_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    hours = _script(monkeypatch, "finetuning_trial").project(_trial())
    assert hours == {"labels": 3.93, "training": 0.79, "together": 4.72}  # of 39.3 h of speech


def _label(said: str, label: str, nano: str, whisper: str, sure: float = 0.99) -> dict[str, Any]:
    texts = {"said": said, "label": label, "nano": nano, "whisper": whisper, "again": label}
    return texts | {"confidence": sure}


def test_a_check_is_judged_by_what_it_keeps(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _script(monkeypatch, "label_study")
    rows = [
        _label("włącz radio", "włącz radio", "włącz lody", "włącz radio"),  # useful
        _label("dobrze", "", "dobrze", ""),  # an empty label is never kept
        _label("mam dwa koty", "mam trzy psy", "mam dwa koty", "mam dwa koty"),  # harmful
    ]
    everything = study.judged(rows, study.CHECKS["none"])
    assert everything["kept_recordings"] == 2
    assert everything["wrong_words"] == pytest.approx(2 / 5)
    assert (everything["useful_labels"], everything["worse_than_nano"]) == (1, 1)
    strict = study.judged(rows, study.CHECKS["Whisper at most 20% different"])
    assert (strict["wrong_words"], strict["kept_useful"], strict["worse_than_nano"]) == (0, 1, 0)


def test_a_check_wins_only_by_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _script(monkeypatch, "label_study")

    def row(wrong: float, words: float = 0.8, useful: float = 0.8) -> dict[str, float]:
        return {"wrong_words": wrong, "kept_words": words, "kept_useful": useful}

    present, other = study.PRESENT, "confidence 0.90"
    confirm = {present: row(0.10), other: row(0.05)}
    assert study.choose({present: row(0.10), other: row(0.07)}, confirm) == other
    assert study.choose({present: row(0.10), other: row(0.08)}, confirm) == present  # too little
    assert study.choose({present: row(0.10), other: row(0.01, words=0.5)}, confirm) == present
    assert study.choose({present: row(0.10), other: row(0.01, useful=0.5)}, confirm) == present
    worse = {present: row(0.10), other: row(0.10)}
    assert study.choose({present: row(0.10), other: row(0.01)}, worse) == present


def test_shared_texts_are_found(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script(monkeypatch, "training_independence")
    text = "to jest zdanie które ma dokładnie osiem słów"
    sequences, whole = script._sequences([text]), {text, "włącz radio proszę", "tak"}
    assert script.reasons(f"panie prezesie {text} dziękuję", sequences, whole) == [
        "shares eight words"
    ]
    assert script.reasons("włącz radio proszę", sequences, whole) == ["same text"]
    assert script.reasons("tak", sequences, whole) == []
