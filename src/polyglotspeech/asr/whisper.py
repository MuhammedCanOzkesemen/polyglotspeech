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

from polyglotspeech.asr.confidence import ConfidenceRecorder, Hypothesis
from polyglotspeech.languages import Language, get_spec

WHISPER_SAMPLE_RATE = 16_000
# Whisper's encoder window. Longer audio is decoded with the long-form algorithm.
SHORT_FORM_MAX_SECONDS = 30.0
_SHORT_FORM_MAX_SAMPLES = round(SHORT_FORM_MAX_SECONDS * WHISPER_SAMPLE_RATE)
# Decoder prompt (start, language, task and, in short-form, no-timestamps) plus new tokens
# must stay within Whisper's 448 decoder positions. In long-form the limit is per window.
MAX_NEW_TOKENS = 440
# Where a training run stores its final adapter in the model repository (see train.runner).
ADAPTER_SUBFOLDER = "adapter"
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# The run record names the exact base model. It applies to the run's checkpoints too.
_RUN_RECORD = f"{ADAPTER_SUBFOLDER}/run_info.json"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A Hugging Face model pinned to a full commit hash."""

    repo_id: str
    revision: str

    @property
    def label(self) -> str:
        """Short identifier for logs and result directories."""
        return f"{self.repo_id}@{self.revision[:12]}"


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """A LoRA adapter of a training run, pinned to a commit of its model repository.

    ``path`` is the directory within the repository: the final adapter, or a checkpoint such as
    ``checkpoints/checkpoint-50``. ``scale`` multiplies the learned weight change: 0 would be the
    base model, 1 is the adapter as trained.
    """

    repo_id: str
    revision: str
    path: str = ADAPTER_SUBFOLDER
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.scale <= 1:
            raise ValueError("The adapter scale must be above 0 and at most 1")

    @property
    def label(self) -> str:
        """Short identifier for messages."""
        return f"{self.repo_id}@{self.revision[:12]}/{self.path}"


BASELINE_MODEL = ModelSpec("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")
# Whisper models by short name. Licences: Apache 2.0, large-v3-turbo MIT.
WHISPER_MODELS = {
    "small": BASELINE_MODEL,
    "medium": ModelSpec("openai/whisper-medium", "abdf7c39ab9d0397620ccaea8974cc764cd0953e"),
    "large-v3": ModelSpec("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
    "large-v3-turbo": ModelSpec(
        "openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    ),
    # large-v3 trained further on Turkish by turkish-sa-asr; Apache 2.0 with a NOTICE file.
    "bitig-large-v1": ModelSpec(
        "turkish-sa-asr/bitig-large-v1.0", "6c33b0f0d82c4822eaf6ec9258ef37c494d85ec3"
    ),
}
# Whisper models that are meant for one language only.
MODEL_LANGUAGES = {"bitig-large-v1": (Language.TURKISH,)}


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


class Recognizer(Protocol):
    """Anything that turns 16 kHz mono waveforms into text with a confidence."""

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]: ...


class Transcriber(Recognizer, Protocol):
    """One loaded model with the settings that determine its results."""

    @property
    def model(self) -> ModelSpec: ...

    @property
    def decoding(self) -> DecodingConfig: ...

    @property
    def device(self) -> str: ...

    @property
    def precision(self) -> str: ...

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]: ...


FP16 = "fp16"
FP32 = "fp32"
DTYPE_NAMES = {FP16: "float16", FP32: "float32"}  # names of the PyTorch types


def default_device() -> str:
    """The GPU if there is one."""
    import torch  # optional dependency, imported on use

    return "cuda" if torch.cuda.is_available() else "cpu"


def default_precision(device: str) -> str:
    """FP16 on a GPU, FP32 on a CPU."""
    return FP16 if device.startswith("cuda") else FP32


def resolve_dtype(precision: str | None, device: str) -> Any:
    """The PyTorch type for a precision, or for the device's default precision."""
    import torch  # optional dependency, imported on use

    return getattr(torch, DTYPE_NAMES[precision or default_precision(device)])


def precision_of(model: Any) -> str:
    """The precision a loaded model really has, for the run record."""
    dtype = str(model.dtype).removeprefix("torch.")
    return next((name for name, value in DTYPE_NAMES.items() if value == dtype), dtype)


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


def download_adapter(adapter: AdapterSpec) -> tuple[Path, ModelSpec]:
    """Download a LoRA adapter at a pinned commit.

    Only the configuration, the safetensors weights and the run record are fetched, so PEFT
    cannot fall back to a pickle file, which could run code when loaded.

    Returns:
        The adapter's local directory and the base model it was trained on.
    """
    from huggingface_hub import snapshot_download

    files = [*(f"{adapter.path}/{name}" for name in _ADAPTER_FILES), _RUN_RECORD]
    root = Path(snapshot_download(adapter.repo_id, revision=adapter.revision, allow_patterns=files))
    for name in files:
        if not (root / name).is_file():
            raise FileNotFoundError(f"{adapter.repo_id}@{adapter.revision[:12]} has no {name}")
    record = json.loads((root / _RUN_RECORD).read_text(encoding="utf-8"))
    return root / adapter.path, ModelSpec(**record["config"]["base_model"])


def merge_adapter(model: Any, adapter_dir: Path, scale: float = 1.0) -> Any:
    """Merge LoRA weights into the model, optionally at reduced strength.

    LoRA adds ``lora_B @ lora_A`` (times a constant) to each weight matrix, so scaling
    ``lora_B`` scales the whole change. The merged model has the base model's architecture, so
    speed and memory are the same.
    """
    import torch
    from peft import PeftModel

    adapted = PeftModel.from_pretrained(model, str(adapter_dir))
    if scale != 1:
        with torch.no_grad():
            for name, parameter in adapted.named_parameters():
                if "lora_B" in name:
                    parameter.mul_(scale)
    return adapted.merge_and_unload()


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
        adapter: AdapterSpec | None = None,
        precision: str | None = None,
    ) -> WhisperTranscriber:
        """Load a pinned model. Never runs remote code or kernels.

        The default precision is FP16 on CUDA and FP32 on CPU.

        A LoRA ``adapter`` is merged in FP32, the precision it was trained in, before the
        conversion to FP16: the small weight updates are then rounded only once. It is refused
        for any other base model or revision than the one it was trained on.
        """
        import torch  # optional dependency, imported on use
        from transformers import (
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )

        adapter_dir = None
        if adapter:
            adapter_dir, trained_on = download_adapter(adapter)
            if trained_on != spec:
                raise ValueError(
                    f"{adapter.label} was trained on {trained_on.label}, not on {spec.label}"
                )
        device = device or default_device()
        dtype = resolve_dtype(precision, device)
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
        if adapter and adapter_dir:
            model = merge_adapter(model, adapter_dir, adapter.scale).to(dtype)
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

    @property
    def precision(self) -> str:
        return precision_of(self._model)

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        """Transcribe a batch of 16 kHz mono waveforms in the given language.

        Utterances over 30 s are decoded separately with the long-form algorithm; the
        results are returned in the input order.
        """
        return [h.text for h in self._run(audios, language, with_confidence=False)]

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Like :meth:`transcribe`, with a confidence for every text of at most 30 s."""
        return self._run(audios, language, with_confidence=True)

    def _run(
        self,
        audios: Sequence[npt.NDArray[np.float32]],
        language: Language,
        with_confidence: bool,
    ) -> list[Hypothesis]:
        for audio in audios:
            validate_audio(audio)

        results = [Hypothesis("")] * len(audios)
        for long_form in (False, True):
            indices = [i for i, audio in enumerate(audios) if is_long_form(audio) == long_form]
            if not indices:
                continue
            recorder = None
            if with_confidence and not long_form:
                recorder = ConfidenceRecorder(self._model.generation_config.eos_token_id)
            group = self._generate([audios[i] for i in indices], language, long_form, recorder)
            confidences: Sequence[float | None] = (
                recorder.confidences() if recorder else [None] * len(group)
            )
            for index, text, confidence in zip(indices, group, confidences, strict=True):
                results[index] = Hypothesis(text, confidence)
        return results

    def _generate(
        self,
        audios: list[npt.NDArray[np.float32]],
        language: Language,
        long_form: bool,
        recorder: ConfidenceRecorder | None,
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
        options: dict[str, Any] = (
            {"return_timestamps": True, "condition_on_prev_tokens": False} if long_form else {}
        )
        if recorder:
            options["logits_processor"] = [recorder]
        with torch.inference_mode():
            token_ids = self._model.generate(
                features,
                attention_mask=attention_mask,
                language=get_spec(language).whisper_language,
                task="transcribe",
                num_beams=self._decoding.num_beams,
                max_new_tokens=self._decoding.max_new_tokens,
                **options,
            )
        # Timestamp tokens are removed from the text by the tokenizer.
        texts = self._processor.batch_decode(token_ids, skip_special_tokens=True)
        return [str(text).strip() for text in texts]
