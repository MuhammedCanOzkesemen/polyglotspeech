"""Whisper wrapper tests. Model tests use small fakes and never download weights.

Tests that need PyTorch or transformers are skipped where the ``asr`` extra is not
installed (the Windows development machine); CI installs it and runs them.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from polyglotspeech.asr.whisper import (
    BASELINE_MODEL,
    MODEL_LANGUAGES,
    SHORT_FORM_MAX_SECONDS,
    WHISPER_MODELS,
    WHISPER_SAMPLE_RATE,
    DecodingConfig,
    ModelSpec,
    WhisperTranscriber,
    is_long_form,
    validate_audio,
)
from polyglotspeech.languages import Language


def _seconds(duration: float) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.zeros(round(duration * WHISPER_SAMPLE_RATE), dtype=np.float32)


def test_baseline_model_is_pinned_to_a_full_commit_hash() -> None:
    assert BASELINE_MODEL.repo_id == "openai/whisper-small"
    assert len(BASELINE_MODEL.revision) == 40
    assert BASELINE_MODEL.label == "openai/whisper-small@973afd24965f"


def test_every_selectable_model_is_pinned() -> None:
    assert WHISPER_MODELS["small"] == BASELINE_MODEL
    for name, spec in WHISPER_MODELS.items():
        if name not in MODEL_LANGUAGES:
            assert spec.repo_id == f"openai/whisper-{name}"
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)


def test_default_decoding_is_greedy() -> None:
    assert DecodingConfig() == DecodingConfig(
        num_beams=1, max_new_tokens=440, long_form="sequential"
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(1.0, False), (SHORT_FORM_MAX_SECONDS, False), (30.01, True), (31.74, True)],
)
def test_long_form_starts_after_one_whisper_window(seconds: float, expected: bool) -> None:
    assert is_long_form(_seconds(seconds)) is expected


# Regression: FLEURS validation has a 31.74 s English and a 32.04 s Turkish recording,
# which version 1 rejected. Audio of any length is accepted now.
@pytest.mark.parametrize("seconds", [0.1, SHORT_FORM_MAX_SECONDS, 31.74, 32.04, 120.0])
def test_audio_of_any_duration_is_valid(seconds: float) -> None:
    validate_audio(_seconds(seconds))


@pytest.mark.parametrize(
    ("audio", "message"),
    [
        (np.zeros((2, 16_000), dtype=np.float32), "mono"),
        (np.zeros(0, dtype=np.float32), "empty"),
        (np.array([0.0, np.nan], dtype=np.float32), "NaN or infinite"),
        (np.array([0.0, np.inf], dtype=np.float32), "NaN or infinite"),
    ],
)
def test_invalid_audio_is_rejected(
    audio: np.ndarray[Any, np.dtype[np.float32]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_audio(audio)


_HOP_LENGTH = 160  # samples per mel frame
_WINDOW_FRAMES = 3000  # 30 s


class _FakeModel:
    """Records every generate() call and returns token ids that identify the call."""

    def __init__(self, torch: Any) -> None:
        self._torch = torch
        self.dtype = torch.float32
        self.calls: list[dict[str, Any]] = []
        self.moved_to: str | None = None
        self.in_eval_mode = False

    def generate(self, features: Any, **kwargs: Any) -> Any:
        assert not self._torch.is_grad_enabled()
        self.calls.append({"frames": features.shape[-1], **kwargs})
        call = len(self.calls) - 1
        rows = [[call, row] for row in range(features.shape[0])]
        return self._torch.tensor(rows, dtype=self._torch.long)

    def to(self, device: str) -> _FakeModel:
        self.moved_to = device
        return self

    def eval(self) -> _FakeModel:
        self.in_eval_mode = True
        return self


class _FakeProcessor:
    """Mirrors WhisperFeatureExtractor padding and the attention mask it returns."""

    def __init__(self, torch: Any) -> None:
        self._torch = torch
        self.calls: list[dict[str, Any]] = []

    def feature_extractor(
        self,
        audios: list[Any],
        sampling_rate: int,
        return_attention_mask: bool,
        return_tensors: str,
        truncation: bool = True,
        padding: str = "max_length",
    ) -> Any:
        assert return_tensors == "pt"
        assert return_attention_mask
        self.calls.append(
            {"sampling_rate": sampling_rate, "truncation": truncation, "padding": padding}
        )
        lengths = [len(audio) // _HOP_LENGTH for audio in audios]
        if padding == "longest":
            frames = max(lengths)
        else:  # "max_length": pad, and unless disabled truncate, to one 30 s window
            frames = _WINDOW_FRAMES
            assert not truncation or max(lengths) <= frames, "audio would be truncated"
        mask = self._torch.zeros((len(audios), frames), dtype=self._torch.int32)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        return SimpleNamespace(
            input_features=self._torch.zeros((len(audios), 80, frames)), attention_mask=mask
        )

    def batch_decode(self, token_ids: Any, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [f"  call {call} row {row} " for call, row in token_ids.tolist()]


class _ScoringModel(_FakeModel):
    """Also shows the scores of one step to the logits processors, like the real generate()."""

    generation_config = SimpleNamespace(eos_token_id=1)

    def generate(self, features: Any, **kwargs: Any) -> Any:
        for processor in kwargs.get("logits_processor", ()):
            processor(None, self._torch.tensor([[0.25, 0.75]] * features.shape[0]).log())
        return super().generate(features, **kwargs)


def test_recognize_adds_a_confidence_to_short_audio_only() -> None:
    torch = pytest.importorskip("torch")
    transcriber = WhisperTranscriber(
        _ScoringModel(torch), _FakeProcessor(torch), BASELINE_MODEL, "cpu"
    )

    short, long = transcriber.recognize([_seconds(2.0), _seconds(31.0)], Language.POLISH)

    assert (short.text, long.text) == ("call 0 row 0", "call 1 row 0")
    assert short.confidence == pytest.approx(0.75)
    assert long.confidence is None


def _transcriber(torch: Any) -> tuple[WhisperTranscriber, _FakeModel, _FakeProcessor]:
    model, processor = _FakeModel(torch), _FakeProcessor(torch)
    return WhisperTranscriber(model, processor, BASELINE_MODEL, "cpu"), model, processor


def test_short_form_forces_language_and_task() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, processor = _transcriber(torch)

    texts = transcriber.transcribe([_seconds(1.0), _seconds(2.0)], Language.TURKISH)

    assert texts == ["call 0 row 0", "call 0 row 1"]
    assert processor.calls == [
        {"sampling_rate": WHISPER_SAMPLE_RATE, "truncation": True, "padding": "max_length"}
    ]
    (call,) = model.calls
    call.pop("attention_mask")
    assert call == {
        "frames": _WINDOW_FRAMES,
        "language": "turkish",
        "task": "transcribe",
        "num_beams": 1,
        "max_new_tokens": 440,
    }


def test_short_form_passes_the_attention_mask_for_different_lengths() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, _ = _transcriber(torch)

    transcriber.transcribe([_seconds(1.0), _seconds(12.5), _seconds(30.0)], Language.POLISH)

    mask = model.calls[0]["attention_mask"]
    assert mask.shape == (3, _WINDOW_FRAMES)
    assert mask.sum(dim=-1).tolist() == [100, 1250, 3000]


def test_long_audio_is_decoded_whole_with_the_long_form_algorithm() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, processor = _transcriber(torch)

    texts = transcriber.transcribe([_seconds(31.74), _seconds(45.0)], Language.ENGLISH)

    assert texts == ["call 0 row 0", "call 0 row 1"]
    assert processor.calls == [
        {"sampling_rate": WHISPER_SAMPLE_RATE, "truncation": False, "padding": "longest"}
    ]
    (call,) = model.calls
    # Every frame of the longest utterance reaches the model: nothing is cut.
    assert call["frames"] == 4500
    assert call["attention_mask"].sum(dim=-1).tolist() == [3174, 4500]
    assert call["return_timestamps"] is True
    assert call["condition_on_prev_tokens"] is False
    assert call["num_beams"] == 1
    assert "temperature" not in call  # greedy, no temperature fallback


def test_mixed_batch_decodes_short_and_long_audio_separately_in_input_order() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, processor = _transcriber(torch)
    audios = [_seconds(5.0), _seconds(31.74), _seconds(2.0), _seconds(32.04)]

    texts = transcriber.transcribe(audios, Language.TURKISH)

    # call 0: short-form group (items 0 and 2); call 1: long-form group (items 1 and 3)
    assert texts == ["call 0 row 0", "call 1 row 0", "call 0 row 1", "call 1 row 1"]
    assert [c["frames"] for c in model.calls] == [_WINDOW_FRAMES, 3204]
    assert "return_timestamps" not in model.calls[0]
    assert model.calls[1]["return_timestamps"] is True
    assert [c["padding"] for c in processor.calls] == ["max_length", "longest"]


def test_short_audio_is_decoded_the_same_way_with_or_without_long_audio() -> None:
    torch = pytest.importorskip("torch")
    alone, alone_model, _ = _transcriber(torch)
    mixed, mixed_model, _ = _transcriber(torch)

    alone.transcribe([_seconds(5.0)], Language.POLISH)
    mixed.transcribe([_seconds(5.0), _seconds(40.0)], Language.POLISH)

    alone_call, mixed_call = alone_model.calls[0], mixed_model.calls[0]
    assert torch.equal(alone_call.pop("attention_mask"), mixed_call.pop("attention_mask"))
    assert alone_call == mixed_call


def test_transcribe_validates_audio_before_inference() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, _ = _transcriber(torch)

    with pytest.raises(ValueError, match="NaN or infinite"):
        transcriber.transcribe(
            [_seconds(1.0), np.array([np.nan], dtype=np.float32)], Language.POLISH
        )
    assert model.calls == []


def test_transcribe_of_no_audio_returns_nothing() -> None:
    torch = pytest.importorskip("torch")
    transcriber, model, _ = _transcriber(torch)
    assert transcriber.transcribe([], Language.ENGLISH) == []
    assert model.calls == []


def test_from_pretrained_pins_revision_and_disables_remote_code_and_kernels(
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
        "use_kernels": False,
    }
    assert model.moved_to == "cpu"
    assert model.in_eval_mode
    assert transcriber.model == spec
    assert transcriber.device == "cpu"
    assert transcriber.decoding == DecodingConfig()
