"""Whisper wrapper tests. Model tests use small fakes and never download weights.

Tests that need PyTorch or transformers are skipped where the ``asr`` extra is not
installed (the Windows development machine); CI installs it and runs them.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from polyglotspeech.asr.whisper import (
    BASELINE_MODEL,
    MAX_AUDIO_SECONDS,
    WHISPER_SAMPLE_RATE,
    DecodingConfig,
    ModelSpec,
    WhisperTranscriber,
    validate_audio,
)
from polyglotspeech.languages import Language


def _seconds(duration: float) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.zeros(round(duration * WHISPER_SAMPLE_RATE), dtype=np.float32)


def test_baseline_model_is_pinned_to_a_full_commit_hash() -> None:
    assert BASELINE_MODEL.repo_id == "openai/whisper-small"
    assert len(BASELINE_MODEL.revision) == 40
    assert BASELINE_MODEL.label == "openai/whisper-small@973afd24965f"


def test_default_decoding_is_greedy() -> None:
    assert DecodingConfig() == DecodingConfig(num_beams=1, max_new_tokens=440)


def test_valid_audio_passes() -> None:
    validate_audio(_seconds(MAX_AUDIO_SECONDS))


@pytest.mark.parametrize(
    ("audio", "message"),
    [
        (np.zeros((2, 16_000), dtype=np.float32), "mono"),
        (np.zeros(0, dtype=np.float32), "empty"),
        (_seconds(MAX_AUDIO_SECONDS + 0.1), "at most 30 s"),
        (np.array([0.0, np.nan], dtype=np.float32), "NaN or infinite"),
        (np.array([0.0, np.inf], dtype=np.float32), "NaN or infinite"),
    ],
)
def test_invalid_audio_is_rejected(
    audio: np.ndarray[Any, np.dtype[np.float32]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_audio(audio)


class _FakeModel:
    def __init__(self, torch: Any) -> None:
        self._torch = torch
        self.dtype = torch.float32
        self.generate_kwargs: dict[str, Any] = {}
        self.moved_to: str | None = None
        self.in_eval_mode = False

    def generate(self, features: Any, **kwargs: Any) -> Any:
        self.generate_kwargs = kwargs
        assert not self._torch.is_grad_enabled()
        return self._torch.ones((features.shape[0], 4), dtype=self._torch.long)

    def to(self, device: str) -> _FakeModel:
        self.moved_to = device
        return self

    def eval(self) -> _FakeModel:
        self.in_eval_mode = True
        return self


class _FakeProcessor:
    def __init__(self, torch: Any) -> None:
        self._torch = torch
        self.sampling_rates: list[int] = []

    def feature_extractor(
        self,
        audios: list[Any],
        sampling_rate: int,
        return_attention_mask: bool,
        return_tensors: str,
    ) -> Any:
        # Mirrors WhisperFeatureExtractor: pad to 3000 frames (30 s, hop 160 samples) and
        # mark each utterance's real frames in the attention mask.
        assert return_tensors == "pt"
        assert return_attention_mask
        self.sampling_rates.append(sampling_rate)
        mask = self._torch.zeros((len(audios), 3000), dtype=self._torch.int32)
        for row, audio in enumerate(audios):
            mask[row, : len(audio) // 160] = 1
        return SimpleNamespace(
            input_features=self._torch.zeros((len(audios), 80, 3000)), attention_mask=mask
        )

    def batch_decode(self, token_ids: Any, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [f"  text {index} " for index in range(token_ids.shape[0])]


def test_transcribe_forces_language_and_task() -> None:
    torch = pytest.importorskip("torch")
    model, processor = _FakeModel(torch), _FakeProcessor(torch)
    transcriber = WhisperTranscriber(model, processor, BASELINE_MODEL, "cpu")

    texts = transcriber.transcribe([_seconds(1.0), _seconds(2.0)], Language.TURKISH)

    assert texts == ["text 0", "text 1"]
    assert processor.sampling_rates == [WHISPER_SAMPLE_RATE]
    kwargs = dict(model.generate_kwargs)
    kwargs.pop("attention_mask")
    assert kwargs == {
        "language": "turkish",
        "task": "transcribe",
        "num_beams": 1,
        "max_new_tokens": 440,
    }


def test_transcribe_passes_the_attention_mask_for_utterances_of_different_lengths() -> None:
    torch = pytest.importorskip("torch")
    model = _FakeModel(torch)
    transcriber = WhisperTranscriber(model, _FakeProcessor(torch), BASELINE_MODEL, "cpu")

    transcriber.transcribe([_seconds(1.0), _seconds(12.5), _seconds(30.0)], Language.POLISH)

    mask = model.generate_kwargs["attention_mask"]
    assert mask.shape == (3, 3000)
    assert mask.sum(dim=-1).tolist() == [100, 1250, 3000]


def test_transcribe_validates_audio_before_inference() -> None:
    torch = pytest.importorskip("torch")
    model = _FakeModel(torch)
    transcriber = WhisperTranscriber(model, _FakeProcessor(torch), BASELINE_MODEL, "cpu")

    with pytest.raises(ValueError, match="at most 30 s"):
        transcriber.transcribe([_seconds(1.0), _seconds(31.0)], Language.POLISH)
    assert model.generate_kwargs == {}


def test_transcribe_of_no_audio_returns_nothing() -> None:
    torch = pytest.importorskip("torch")
    transcriber = WhisperTranscriber(
        _FakeModel(torch), _FakeProcessor(torch), BASELINE_MODEL, "cpu"
    )
    assert transcriber.transcribe([], Language.ENGLISH) == []


def test_from_pretrained_pins_revision_and_disables_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    calls: dict[str, dict[str, Any]] = {}
    model = _FakeModel(torch)

    def fake_processor(repo_id: str, **kwargs: Any) -> _FakeProcessor:
        calls["processor"] = {"repo_id": repo_id, **kwargs}
        return _FakeProcessor(torch)

    def fake_model(repo_id: str, **kwargs: Any) -> _FakeModel:
        calls["model"] = {"repo_id": repo_id, **kwargs}
        return model

    monkeypatch.setattr(
        transformers.WhisperProcessor, "from_pretrained", staticmethod(fake_processor)
    )
    monkeypatch.setattr(
        transformers.WhisperForConditionalGeneration, "from_pretrained", staticmethod(fake_model)
    )
    spec = ModelSpec("example/whisper", "a" * 40)

    transcriber = WhisperTranscriber.from_pretrained(spec, device="cpu")

    assert calls["processor"] == {
        "repo_id": "example/whisper",
        "revision": "a" * 40,
        "trust_remote_code": False,
    }
    assert calls["model"] == {
        "repo_id": "example/whisper",
        "revision": "a" * 40,
        "dtype": torch.float32,
        "use_safetensors": True,
        "trust_remote_code": False,
    }
    assert model.moved_to == "cpu"
    assert model.in_eval_mode
    assert transcriber.model == spec
    assert transcriber.device == "cpu"
    assert transcriber.decoding == DecodingConfig()
