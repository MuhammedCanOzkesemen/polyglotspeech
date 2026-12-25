from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.asr.small import SMALL_MODELS, SmallTranscriber, load_small
from polyglotspeech.languages import Language

RATE = 16_000


class _Stream:
    def __init__(self) -> None:
        self.seconds: list[float] = []
        self.finished = False
        self.result = SimpleNamespace(text="")

    def accept_waveform(self, rate: int, audio: npt.NDArray[np.float32]) -> None:
        self.seconds.append(round(audio.size / rate, 2))

    def input_finished(self) -> None:
        self.finished = True


class _Recognizer:
    """Needs two steps for a stream, as the real one does for every piece of it."""

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.streams: list[_Stream] = []
        self.steps = 0

    def create_stream(self) -> _Stream:
        self.streams.append(_Stream())
        return self.streams[-1]

    def is_ready(self, stream: _Stream) -> bool:
        return stream.finished and self.steps < 2

    def decode_stream(self, stream: _Stream) -> None:
        self.steps += 1
        stream.result.text = " Evet. "

    def get_result(self, stream: _Stream) -> str:
        return " evet"


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The package is not installed for unit tests; the product test in CI runs the real one."""
    seen = SimpleNamespace(recognizers=[], downloads=[])

    def load(**options: Any) -> _Recognizer:
        recognizer = _Recognizer(**options)
        seen.recognizers.append(recognizer)
        return recognizer

    def download(repo_id: str, **options: Any) -> str:
        seen.downloads.append((repo_id, options["revision"], options["allow_patterns"]))
        return "cache"

    kind = SimpleNamespace(from_transducer=load)
    package = SimpleNamespace(OnlineRecognizer=kind, OfflineRecognizer=kind)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", package)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return seen


def _audio(seconds: float) -> npt.NDArray[np.float32]:
    return np.zeros(round(seconds * RATE), dtype=np.float32)


def test_seda_hears_silence_after_the_recording_and_decodes_everything(
    loaded: SimpleNamespace,
) -> None:
    (hypothesis,) = load_small("seda-v0.2").recognize([_audio(1.0)], Language.TURKISH)

    assert (hypothesis.text, hypothesis.confidence) == ("evet", None)
    (recognizer,) = loaded.recognizers
    assert recognizer.streams[0].seconds == [1.0, 1.88]
    assert recognizer.steps == 2
    assert Path(recognizer.options["lm"]) == Path("cache/lm/rnnlm.int8.onnx")


def test_kulak_gets_the_recording_as_it_is(loaded: SimpleNamespace) -> None:
    (hypothesis,) = load_small("ufakzeka-kulak").recognize([_audio(1.0)], Language.TURKISH)
    assert hypothesis.text == "Evet."
    assert loaded.recognizers[0].streams[0].seconds == [1.0]


@pytest.mark.parametrize("name", SMALL_MODELS)
def test_only_needed_files_of_a_pinned_commit_are_loaded(
    loaded: SimpleNamespace, name: str
) -> None:
    model = load_small(name).model
    ((repo_id, revision, patterns),) = loaded.downloads
    assert (repo_id, revision) == (model.repo_id, model.revision)
    assert len(revision) == 40
    assert not any("*" in pattern or "formatter" in pattern for pattern in patterns)


def test_other_languages_and_empty_audio_are_refused() -> None:
    small = SmallTranscriber(lambda audio: "", SMALL_MODELS["seda-v0.2"])
    with pytest.raises(ValueError, match="does not support Polish"):
        small.recognize([_audio(1.0)], Language.POLISH)
    with pytest.raises(ValueError, match="empty"):
        small.recognize([_audio(0.0)], Language.TURKISH)
