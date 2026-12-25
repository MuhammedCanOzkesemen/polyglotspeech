"""The same models in faster engines: CTranslate2 and transcribe.cpp.

transformers is the reference. These engines need converted files, which are pinned to a commit
like the originals. Both formats hold only numbers and text, so loading them runs no code.

* **CTranslate2** (MIT) is the engine inside faster-whisper. It is called directly: our pipeline
  already finds speech and divides audio, and features, prompt and text conversion stay those of
  transformers. Whisper only.
* **transcribe.cpp** (MIT) runs Whisper and Cohere. Version 0.6.0 does not fill in token
  probabilities for either of them, so there is no confidence.

Neither package is a dependency of the project while the comparison is open; see
requirements/engines.txt.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.cohere import COHERE_LANGUAGES, COHERE_MODELS, TRANSCRIPT_MODE
from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.whisper import (
    DTYPE_NAMES,
    WHISPER_MODELS,
    WHISPER_SAMPLE_RATE,
    DecodingConfig,
    ModelSpec,
    Transcriber,
    default_device,
    default_precision,
    is_long_form,
    validate_audio,
)
from polyglotspeech.languages import Language, get_spec

TRANSFORMERS = "transformers"
CTRANSLATE2 = "ctranslate2"
TRANSCRIBE_CPP = "transcribe.cpp"
ENGINES = (TRANSFORMERS, CTRANSLATE2, TRANSCRIBE_CPP)
INT8 = "int8"  # CTranslate2 only: half the time on a processor, nearly the same text
_COMPUTE_TYPES = {**DTYPE_NAMES, INT8: "int8"}


@dataclass(frozen=True, slots=True)
class EngineFiles:
    """A converted model. ``path`` is a file or directory in its repository."""

    spec: ModelSpec
    path: str = ""


_LARGE, _TURBO = WHISPER_MODELS["large-v3"], WHISPER_MODELS["large-v3-turbo"]
_BITIG = WHISPER_MODELS["bitig-large-v1"]
# Converted files by engine and original model, all in FP16. Licences as for the originals.
ENGINE_FILES: dict[str, dict[ModelSpec, EngineFiles]] = {
    CTRANSLATE2: {
        WHISPER_MODELS["small"]: EngineFiles(  # to recognise the language
            ModelSpec("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120")
        ),
        _LARGE: EngineFiles(
            ModelSpec("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478")
        ),
        _TURBO: EngineFiles(
            ModelSpec(
                "dropbox-dash/faster-whisper-large-v3-turbo",
                "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
            )
        ),
        _BITIG: EngineFiles(_BITIG, "ct2"),
    },
    TRANSCRIBE_CPP: {
        _LARGE: EngineFiles(
            ModelSpec(
                "handy-computer/whisper-large-v3-gguf", "274ad1d1cf680b7ee53cc70f78461394cd3a344b"
            ),
            "whisper-large-v3-F16.gguf",
        ),
        _TURBO: EngineFiles(
            ModelSpec(
                "handy-computer/whisper-large-v3-turbo-gguf",
                "18ada752005f5fddef499256f9a458d0b37a203a",
            ),
            "whisper-large-v3-turbo-F16.gguf",
        ),
        # Converted from an earlier commit of the original; its weights are identical (SHA-256).
        COHERE_MODELS["cohere-transcribe-2"]: EngineFiles(
            ModelSpec(
                "handy-computer/cohere-transcribe-2.0-gguf",
                "c5ee570b152bafdede71a08da15a10526d889209",
            ),
            "cohere-transcribe-2.0-F16.gguf",
        ),
    },
}
_CTRANSLATE2_FILES = ("config.json", "model.bin", "vocabulary.json", "vocabulary.txt")
_CUDA_12_LIBRARIES = ("libcublasLt.so.12", "libcublas.so.12")


def has_files(engine: str, model: ModelSpec) -> bool:
    """Whether an engine can run a model."""
    return engine == TRANSFORMERS or model in ENGINE_FILES[engine]


def load_engine(
    engine: str, model: ModelSpec, device: str | None = None, precision: str | None = None
) -> Transcriber:
    """Load the converted files of a model into CTranslate2 or transcribe.cpp."""
    files = ENGINE_FILES[engine][model]
    if engine == CTRANSLATE2:
        return CTranslate2Transcriber.from_pretrained(files, model, device, precision)
    return TranscribeCppTranscriber.from_pretrained(files, model, device, precision)


def _load_cuda_12() -> None:
    """Load the CUDA 12 libraries that pip installs where the system does not look.

    Without them CTranslate2 reports the missing library itself.
    """
    package = find_spec("nvidia")
    for root in package.submodule_search_locations or () if package else ():
        for name in _CUDA_12_LIBRARIES:
            library = Path(root) / "cublas" / "lib" / name
            if library.is_file():
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


class _EngineTranscriber:
    """What both engines have in common."""

    def __init__(
        self, spec: ModelSpec, device: str, precision: str, decoding: DecodingConfig
    ) -> None:
        self._spec = spec
        self._device = device
        self._precision = precision
        self._decoding = decoding

    @property
    def model(self) -> ModelSpec:
        """The converted files, not the original model."""
        return self._spec

    @property
    def decoding(self) -> DecodingConfig:
        return self._decoding

    @property
    def device(self) -> str:
        return self._device

    @property
    def precision(self) -> str:
        return self._precision

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        raise NotImplementedError

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        """Transcribe a batch of 16 kHz mono waveforms in the given language."""
        return [hypothesis.text for hypothesis in self.recognize(audios, language)]


class CTranslate2Transcriber(_EngineTranscriber):
    """Whisper in CTranslate2, with the features and the tokenizer of transformers."""

    def __init__(
        self, model: Any, processor: Any, spec: ModelSpec, device: str, precision: str
    ) -> None:
        super().__init__(spec, device, precision, DecodingConfig(long_form="not supported"))
        self._model = model
        self._processor = processor

    @classmethod
    def from_pretrained(
        cls,
        files: EngineFiles,
        original: ModelSpec,
        device: str | None = None,
        precision: str | None = None,
    ) -> CTranslate2Transcriber:
        """Load pinned files. FP16 on CUDA and FP32 on CPU unless ``precision`` is given.

        INT8 is made from the same files while they are loaded.
        """
        import ctranslate2  # optional dependency, imported on use
        from huggingface_hub import snapshot_download
        from transformers import WhisperProcessor

        device = device or default_device()
        precision = precision or default_precision(device)
        names = [f"{files.path}/{name}".lstrip("/") for name in _CTRANSLATE2_FILES]
        root = snapshot_download(
            files.spec.repo_id, revision=files.spec.revision, allow_patterns=names
        )
        processor = WhisperProcessor.from_pretrained(
            original.repo_id, revision=original.revision, trust_remote_code=False
        )
        if device.startswith("cuda"):
            _load_cuda_12()
        model = ctranslate2.models.Whisper(
            str(Path(root) / files.path), device=device, compute_type=_COMPUTE_TYPES[precision]
        )
        return cls(model, processor, files.spec, device, precision)

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Transcribe a batch of 16 kHz mono waveforms of at most 30 s.

        Raises:
            ValueError: If an audio is not usable or too long. The pipeline divides audio first.
        """
        for audio in audios:
            validate_audio(audio)
            if is_long_form(audio):
                raise ValueError("CTranslate2 gets at most 30 s of audio at a time")
        if not audios:
            return []

        tokenizer = self._processor.tokenizer
        prompt = tokenizer.convert_tokens_to_ids(
            ["<|startoftranscript|>", f"<|{language.value}|>", "<|transcribe|>", "<|notimestamps|>"]
        )
        results = self._model.generate(
            self._features(audios),
            [prompt] * len(audios),
            beam_size=self._decoding.num_beams,
            max_length=len(prompt) + self._decoding.max_new_tokens,
            return_scores=True,
        )
        hypotheses = []
        for result in results:
            tokens = result.sequences_ids[0]
            # The score is the sum of the log probabilities, the end token included, divided by
            # the number of tokens without it.
            mean = result.scores[0] * len(tokens) / (len(tokens) + 1)
            text = str(tokenizer.decode(tokens, skip_special_tokens=True)).strip()
            hypotheses.append(Hypothesis(text, math.exp(mean) if tokens else None))
        return hypotheses

    def language_probabilities(
        self, audios: Sequence[npt.NDArray[np.float32]]
    ) -> list[dict[Language, float]]:
        """How likely each of our languages is spoken, given that it is one of them.

        Whisper judges the first 30 s.
        """
        results = []
        for found in self._model.detect_language(self._features(audios)):
            scores = dict(found)
            ours = {language: float(scores[f"<|{language.value}|>"]) for language in Language}
            total = sum(ours.values()) or 1.0
            results.append({language: score / total for language, score in ours.items()})
        return results

    def _features(self, audios: Sequence[npt.NDArray[np.float32]]) -> Any:
        import ctranslate2  # optional dependency, imported on use

        features = self._processor.feature_extractor(
            list(audios), sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="np"
        ).input_features
        return ctranslate2.StorageView.from_array(np.ascontiguousarray(features, dtype=np.float32))


class TranscribeCppTranscriber(_EngineTranscriber):
    """Whisper or Cohere in transcribe.cpp. One recording at a time."""

    def __init__(
        self,
        session: Any,
        options: dict[str, Any],
        languages: Sequence[Language],
        spec: ModelSpec,
        device: str,
        precision: str,
    ) -> None:
        super().__init__(spec, device, precision, DecodingConfig(long_form="by the engine"))
        self._session = session
        self._options = options
        self._languages = tuple(languages)

    @classmethod
    def from_pretrained(
        cls,
        files: EngineFiles,
        original: ModelSpec,
        device: str | None = None,
        precision: str | None = None,
    ) -> TranscribeCppTranscriber:
        """Load a pinned file. The engine computes in FP16 on CUDA and in FP32 on a CPU.

        Raises:
            ValueError: If another precision is requested.
        """
        import transcribe_cpp  # optional dependency, imported on use
        from huggingface_hub import hf_hub_download

        device = device or default_device()
        actual = default_precision(device)
        if precision not in (None, actual):
            raise ValueError(f"transcribe.cpp computes in {actual} on {device}")
        path = hf_hub_download(files.spec.repo_id, files.path, revision=files.spec.revision)
        # Naming the backend makes a missing GPU an error instead of a silent change to the CPU.
        model = transcribe_cpp.Model(path, backend="cuda" if device.startswith("cuda") else "cpu")
        options: dict[str, Any] = {"timestamps": "none"}
        languages = tuple(Language)
        if original in COHERE_MODELS.values():
            options["transcript_style"] = TRANSCRIPT_MODE
            languages = COHERE_LANGUAGES
        else:
            # Greedy, without repeating a doubtful piece at a higher temperature: as elsewhere.
            options["family"] = transcribe_cpp.WhisperRunOptions(
                temperature=0.0, temperature_inc=0.0
            )
        return cls(model.session(), options, languages, files.spec, device, actual)

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Transcribe 16 kHz mono waveforms one after another.

        Raises:
            ValueError: If an audio is not usable or the model does not know the language.
        """
        if language not in self._languages:
            raise ValueError(
                f"{self._spec.label} does not support {get_spec(language).display_name}"
            )
        for audio in audios:
            validate_audio(audio)

        import transcribe_cpp  # optional dependency, imported on use

        hypotheses = []
        for audio in audios:
            try:
                result = self._session.run(audio, language=language.value, **self._options)
            except transcribe_cpp.OutputTruncated as error:
                result = error.partial_result  # a loop, kept and counted as with transformers
            hypotheses.append(Hypothesis(result.text.strip()))
        return hypotheses
