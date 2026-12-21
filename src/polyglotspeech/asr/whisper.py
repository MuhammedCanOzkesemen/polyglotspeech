"""Whisper speech recognition with pinned model revisions.

Requires the optional ``asr`` extra (PyTorch and transformers). Those libraries are imported
only when a model is loaded, so the rest of the package works without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from polyglotspeech.languages import Language, get_spec

WHISPER_SAMPLE_RATE = 16_000
# Whisper encodes 30-second windows; longer audio needs chunking, which is not supported.
MAX_AUDIO_SECONDS = 30.0
# Decoder prompt (start, language, task, no-timestamps) plus new tokens must stay within
# Whisper's 448 decoder positions.
MAX_NEW_TOKENS = 440


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A Hugging Face model pinned to a full commit hash."""

    repo_id: str
    revision: str

    @property
    def label(self) -> str:
        """Short identifier for logs and result directories."""
        return f"{self.repo_id}@{self.revision[:12]}"


BASELINE_MODEL = ModelSpec("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")


@dataclass(frozen=True, slots=True)
class DecodingConfig:
    """Decoding settings. Greedy decoding keeps runs deterministic and comparable."""

    num_beams: int = 1
    max_new_tokens: int = MAX_NEW_TOKENS


class Transcriber(Protocol):
    """Anything that turns 16 kHz mono waveforms into text."""

    @property
    def model(self) -> ModelSpec: ...

    @property
    def decoding(self) -> DecodingConfig: ...

    @property
    def device(self) -> str: ...

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]: ...


def validate_audio(audio: npt.NDArray[np.float32]) -> None:
    """Check that a waveform can be transcribed in a single Whisper window.

    Raises:
        ValueError: If the waveform is not 1-D, is empty, too long or not finite.
    """
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio (1-D), got shape {audio.shape}")
    if audio.size == 0:
        raise ValueError("Audio is empty")
    seconds = audio.size / WHISPER_SAMPLE_RATE
    if seconds > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio is {seconds:.1f} s; at most {MAX_AUDIO_SECONDS:.0f} s supported")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values")


class WhisperTranscriber:
    """Batch transcription with a Whisper model.

    Use :meth:`from_pretrained` to load a pinned model. The constructor takes an already
    loaded model and processor, which keeps the class testable without downloads.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        spec: ModelSpec,
        device: str,
        decoding: DecodingConfig | None = None,
    ) -> None:
        self._model = model
        self._processor = processor
        self._spec = spec
        self._device = device
        self._decoding = decoding or DecodingConfig()

    @classmethod
    def from_pretrained(
        cls,
        spec: ModelSpec,
        device: str | None = None,
        decoding: DecodingConfig | None = None,
    ) -> WhisperTranscriber:
        """Load a pinned model. FP16 on CUDA, FP32 on CPU. Never runs remote code."""
        import torch  # optional dependency, imported on use
        from transformers import (
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        processor = WhisperProcessor.from_pretrained(
            spec.repo_id, revision=spec.revision, trust_remote_code=False
        )
        model = WhisperForConditionalGeneration.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            dtype=dtype,
            use_safetensors=True,
            trust_remote_code=False,
        )
        model.to(device).eval()
        return cls(model, processor, spec, device, decoding)

    @property
    def model(self) -> ModelSpec:
        return self._spec

    @property
    def decoding(self) -> DecodingConfig:
        return self._decoding

    @property
    def device(self) -> str:
        return self._device

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        """Transcribe a batch of 16 kHz mono waveforms in the given language."""
        import torch  # optional dependency, imported on use

        if not audios:
            return []
        for audio in audios:
            validate_audio(audio)

        # The attention mask marks each utterance's real frames inside the 30 s padding.
        # transformers recommends always passing it for batched inference; for audio up
        # to 30 s the current Whisper encoder does not use it, so it only guards against
        # behaviour that depends on it (long-form decoding, token timestamps).
        inputs = self._processor.feature_extractor(
            list(audios),
            sampling_rate=WHISPER_SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        features = inputs.input_features.to(self._device, dtype=self._model.dtype)
        attention_mask = inputs.attention_mask.to(self._device)
        with torch.inference_mode():
            token_ids = self._model.generate(
                features,
                attention_mask=attention_mask,
                language=get_spec(language).whisper_language,
                task="transcribe",
                num_beams=self._decoding.num_beams,
                max_new_tokens=self._decoding.max_new_tokens,
            )
        texts = self._processor.batch_decode(token_ids, skip_special_tokens=True)
        return [str(text).strip() for text in texts]
