from __future__ import annotations

import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.pipeline import SoundCheck
from polyglotspeech.pipeline.soundcheck import CED, LIMIT, features
from polyglotspeech.pipeline.speech import Piece

RATE = 16_000
Audio = npt.NDArray[np.float32]


def _piece(start: float, end: float, probability: float = 0.95) -> Piece:
    return Piece(round(start * RATE), round(end * RATE), end - start, probability)


def _audio(seconds: float) -> Audio:
    return np.full(round(seconds * RATE), 0.01, dtype=np.float32)


def test_words_and_coughs_are_told_apart() -> None:
    word = SoundCheck(lambda audio: {"Speech": 0.8, "Cough": 0.002})
    cough = SoundCheck(lambda audio: {"Speech": 0.01, "Cough": 0.7})
    assert word.is_speech(_audio(4), [_piece(1, 2)])
    assert not cough.is_speech(_audio(4), [_piece(1, 2)])
    assert cough.score(_audio(4), [_piece(1, 2)]) < LIMIT < word.score(_audio(4), [_piece(1, 2)])


def test_the_longest_piece_is_heard_alone_and_with_its_surroundings() -> None:
    heard: list[Audio] = []

    def classify(audio: Audio) -> dict[str, float]:
        heard.append(audio)
        return {}

    SoundCheck(classify).score(_audio(8), [_piece(0.5, 0.8), _piece(6, 6.6)])

    assert [audio.size / RATE for audio in heard] == [0.6, 2.6]
    assert np.abs(heard[0]).max() == pytest.approx(0.1)  # -20 dBFS


def test_very_short_sounds_are_filled_up_for_the_network() -> None:
    heard: list[int] = []

    def classify(audio: Audio) -> dict[str, float]:
        heard.append(audio.size)
        return {}

    SoundCheck(classify).classes(_audio(0.1))
    assert heard == [RATE // 4]


def test_a_surer_detector_and_more_speech_raise_every_part_of_the_score() -> None:
    low = features(0.6, {"Cough": 0.5}, {"Cough": 0.5})
    high = features(0.99, {"Speech": 0.5}, {"Speech": 0.5})
    assert low[0] < high[0]
    assert low[1] < high[1]
    assert low[2] > high[2]
    assert all(np.isfinite(features(1.0, {}, {})))


def test_the_classifier_loads_only_pinned_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The package is not installed for unit tests; the product test in CI runs the real one."""
    downloads: list[Any] = []

    class Tagging:
        def __init__(self, config: Any) -> None:
            self.config = config

        def create_stream(self) -> SimpleNamespace:
            return SimpleNamespace(accept_waveform=lambda rate, audio: None)

        def compute(self, stream: SimpleNamespace) -> Sequence[SimpleNamespace]:
            return [SimpleNamespace(name="Speech", prob=0.5)]

    def download(repo_id: str, **options: Any) -> str:
        downloads.append((repo_id, options))
        return "cache"

    package = SimpleNamespace(
        AudioTagging=Tagging,
        AudioTaggingConfig=SimpleNamespace,
        AudioTaggingModelConfig=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", package)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)

    assert SoundCheck.load().classes(_audio(1)) == {"Speech": 0.5}
    files = ["model.int8.onnx", "class_labels_indices.csv"]
    assert downloads == [(CED.repo_id, {"revision": CED.revision, "allow_patterns": files})]
