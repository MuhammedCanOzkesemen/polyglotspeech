"""Cohere Transcribe speech recognition with a pinned model revision.

An alternative to Whisper for Polish and English; the model does not support Turkish. It follows
the same :class:`~polyglotspeech.asr.whisper.Transcriber` protocol, so evaluation, benchmark and
robustness tests treat both model families alike.

Differences that come with the model:

* Audio over 35 s is cut at quiet points by the model's own feature extractor and the texts are
  joined. Whisper moves a 30 s window by predicted timestamps instead.
* Shorter audio is padded to the longest utterance of the batch, not to 30 s, so short
  utterances are cheaper than with Whisper.

Requires the optional ``asr`` extra. The model code is part of transformers (5.27.0 or later).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import ConfidenceRecorder, Hypothesis
from polyglotspeech.asr.whisper import (
    DecodingConfig,
    ModelSpec,
    default_device,
    precision_of,
    resolve_dtype,
    validate_audio,
)
from polyglotspeech.languages import Language, get_spec

# Pinned like the Whisper models. Licence: Apache 2.0.
COHERE_MODELS = {
    "cohere-transcribe-2": ModelSpec(
        "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"
    ),
}
COHERE_LANGUAGES = (Language.POLISH, Language.ENGLISH)
# The model's default: fillers and repeated words are written down, not cleaned up.
TRANSCRIPT_MODE = "verbatim"


class CohereTranscriber:
    """Batch transcription with a Cohere Transcribe model.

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
        self._decoding = decoding or DecodingConfig(long_form="chunks cut at quiet points")

    @classmethod
    def from_pretrained(
        cls, spec: ModelSpec, device: str | None = None, precision: str | None = None
    ) -> CohereTranscriber:
        """Load a pinned model. FP16 on CUDA and FP32 on CPU unless ``precision`` is given.

        The published weights are BF16, which a T4 cannot compute natively. Never runs remote
        code or kernels.
        """
        from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

        device = device or default_device()
        processor = CohereAsrV2Processor.from_pretrained(
            spec.repo_id, revision=spec.revision, trust_remote_code=False
        )
        model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            spec.repo_id,
            revision=spec.revision,
            dtype=resolve_dtype(precision, device),
            use_safetensors=True,
            trust_remote_code=False,
            use_kernels=False,  # see WhisperTranscriber.from_pretrained
        )
        model.to(device).eval()
        return cls(model, processor, spec, device)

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

        Raises:
            ValueError: If the model does not support the language, or an audio is not usable.
        """
        return [h.text for h in self._run(audios, language, None)]

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Like :meth:`transcribe`, with a confidence for every text."""
        return self._run(
            audios, language, ConfidenceRecorder(self._model.generation_config.eos_token_id)
        )

    def _run(
        self,
        audios: Sequence[npt.NDArray[np.float32]],
        language: Language,
        recorder: ConfidenceRecorder | None,
    ) -> list[Hypothesis]:
        if language not in COHERE_LANGUAGES:
            raise ValueError(
                f"{self._spec.label} does not support {get_spec(language).display_name}"
            )
        for audio in audios:
            validate_audio(audio)
        if not audios:
            return []

        import torch  # optional dependency, imported on use

        inputs = self._processor.apply_transcription_request(
            list(audios), language=language.value, transcript_mode=TRANSCRIPT_MODE
        ).to(self._device, dtype=self._model.dtype)
        with torch.inference_mode():
            token_ids = self._model.generate(
                **inputs,
                do_sample=False,
                num_beams=self._decoding.num_beams,
                max_new_tokens=self._decoding.max_new_tokens,
                **({"logits_processor": [recorder]} if recorder else {}),
            )
        # One row per chunk; the index says which rows belong to the same audio.
        texts = self._processor.decode(
            token_ids, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )
        cleaned = [str(text).strip() for text in texts]
        # Audio over 35 s has several rows, so its confidence is left out.
        if recorder is None or len(token_ids) != len(cleaned):
            return [Hypothesis(text) for text in cleaned]
        return [Hypothesis(*pair) for pair in zip(cleaned, recorder.confidences(), strict=True)]
