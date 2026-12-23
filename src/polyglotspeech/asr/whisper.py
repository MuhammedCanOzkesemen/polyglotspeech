"""Whisper speech recognition with pinned model revisions.

Audio of up to 30 seconds is decoded in one window (short-form). Longer audio is decoded
with Whisper's sequential long-form algorithm (Radford et al., 2022, section 3.8), as
implemented in transformers: the model predicts timestamps and the window moves to the last
complete segment, so no audio is cut or dropped. Short-form and long-form utterances are
always decoded in separate groups, so an utterance's transcript does not depend on which
other utterances share its batch.

Requires the optional ``asr`` extra (PyTorch and transformers). Those libraries are imported
only when a model is loaded, so the rest of the package works without them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from polyglotspeech.languages import Language, get_spec

WHISPER_SAMPLE_RATE = 16_000
# Whisper's encoder window. Longer audio is decoded with the long-form algorithm.
SHORT_FORM_MAX_SECONDS = 30.0
_SHORT_FORM_MAX_SAMPLES = round(SHORT_FORM_MAX_SECONDS * WHISPER_SAMPLE_RATE)
# Decoder prompt (start, language, task and, in short-form, no-timestamps) plus new tokens
# must stay within Whisper's 448 decoder positions. In long-form the limit is per window.
MAX_NEW_TOKENS = 440
# Where a training run stores its adapter in the model repository (see train.runner).
ADAPTER_SUBFOLDER = "adapter"
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "run_info.json")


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
    """Decoding settings. Greedy decoding keeps runs deterministic and comparable.

    ``long_form`` names the algorithm used for audio over 30 s; it is recorded with every
    result. "sequential" means Whisper's own algorithm with greedy decoding, without
    temperature fallback and without conditioning on the previous window's text.
    """

    num_beams: int = 1
    max_new_tokens: int = MAX_NEW_TOKENS
    long_form: str = "sequential"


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


def is_long_form(audio: npt.NDArray[np.float32]) -> bool:
    """Whether a 16 kHz waveform is longer than one 30-second Whisper window."""
    return audio.size > _SHORT_FORM_MAX_SAMPLES


def validate_audio(audio: npt.NDArray[np.float32]) -> None:
    """Check that a waveform can be transcribed. Any duration is accepted.

    Raises:
        ValueError: If the waveform is not 1-D, is empty or not finite.
    """
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio (1-D), got shape {audio.shape}")
    if audio.size == 0:
        raise ValueError("Audio is empty")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values")


def download_adapter(adapter: ModelSpec) -> Path:
    """Download a LoRA adapter at a pinned commit and return its local directory.

    Only the configuration, the safetensors weights and the run record are fetched, so PEFT
    cannot fall back to a pickle file, which could run code when loaded.
    """
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        adapter.repo_id,
        revision=adapter.revision,
        allow_patterns=[f"{ADAPTER_SUBFOLDER}/{name}" for name in _ADAPTER_FILES],
    )
    directory = Path(root) / ADAPTER_SUBFOLDER
    missing = [name for name in _ADAPTER_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{adapter.label} has no {ADAPTER_SUBFOLDER}/{missing[0]}")
    return directory


def merge_adapter(model: Any, base: ModelSpec, adapter_dir: Path) -> Any:
    """Merge LoRA weights into the base model they were trained on.

    The run record names that model and its revision (PEFT records only the name). Any other
    revision would silently be a different model.

    The merged model has the base model's architecture, so speed and memory are the same.
    """
    from peft import PeftModel

    record = json.loads((adapter_dir / "run_info.json").read_text(encoding="utf-8"))
    trained_on = ModelSpec(**record["config"]["base_model"])
    if trained_on != base:
        raise ValueError(f"The adapter was trained on {trained_on.label}, not on {base.label}")
    return PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()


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
        adapter: ModelSpec | None = None,
    ) -> WhisperTranscriber:
        """Load a pinned model. FP16 on CUDA, FP32 on CPU. Never runs remote code or kernels.

        A LoRA ``adapter`` is merged in FP32, the precision it was trained in, before the
        conversion to FP16: the small weight updates are then rounded only once.
        """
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
            dtype=torch.float32 if adapter else dtype,
            use_safetensors=True,
            trust_remote_code=False,
            # transformers 5 otherwise downloads and runs compiled kernels from the Hub (e.g.
            # kernels-community/activation for GELU), not pinned to a commit: unreviewed
            # native code, and numerics that can change between runs.
            use_kernels=False,
        )
        if adapter:
            model = merge_adapter(model, spec, download_adapter(adapter)).to(dtype)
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
        """Transcribe a batch of 16 kHz mono waveforms in the given language.

        Utterances over 30 s are decoded separately with the long-form algorithm; the
        results are returned in the input order.
        """
        for audio in audios:
            validate_audio(audio)

        texts: list[str] = [""] * len(audios)
        for long_form in (False, True):
            indices = [i for i, audio in enumerate(audios) if is_long_form(audio) == long_form]
            if not indices:
                continue
            group = self._generate([audios[i] for i in indices], language, long_form)
            for index, text in zip(indices, group, strict=True):
                texts[index] = text
        return texts

    def _generate(
        self, audios: list[npt.NDArray[np.float32]], language: Language, long_form: bool
    ) -> list[str]:
        import torch  # optional dependency, imported on use

        # The attention mask marks each utterance's real frames inside the padding.
        # transformers requires it for batched long-form decoding and recommends it for
        # all batched inference; the short-form Whisper encoder itself does not use it.
        padding: dict[str, Any] = (
            # Keep every frame (no truncation to 30 s); pad only to the longest utterance.
            {"truncation": False, "padding": "longest"} if long_form else {}
        )
        inputs = self._processor.feature_extractor(
            audios,
            sampling_rate=WHISPER_SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
            **padding,
        )
        features = inputs.input_features.to(self._device, dtype=self._model.dtype)
        attention_mask = inputs.attention_mask.to(self._device)
        long_form_options: dict[str, Any] = (
            {"return_timestamps": True, "condition_on_prev_tokens": False} if long_form else {}
        )
        with torch.inference_mode():
            token_ids = self._model.generate(
                features,
                attention_mask=attention_mask,
                language=get_spec(language).whisper_language,
                task="transcribe",
                num_beams=self._decoding.num_beams,
                max_new_tokens=self._decoding.max_new_tokens,
                **long_form_options,
            )
        # Timestamp tokens are removed from the text by the tokenizer.
        texts = self._processor.batch_decode(token_ids, skip_special_tokens=True)
        return [str(text).strip() for text in texts]
