"""Small Turkish models that need no GPU, in sherpa-onnx (Apache 2.0, C++).

They are transducers: for every moment of the audio they may decide to write nothing. Whisper has to
write something, and turns a cough into a sentence (docs/turkish-latency.md). In the product, a
small model therefore decides whether a short sound contains words before Whisper hears it.

The files are ONNX graphs and tables, pinned to a commit. Loading them runs no code of their
authors. sherpa-onnx is not a dependency of the project; see requirements/engines.txt.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, ModelSpec, validate_audio
from polyglotspeech.languages import Language, get_spec

SMALL_MODELS = {
    # CC BY-SA 4.0, 66 million parameters. Writes lower case without punctuation.
    "seda-v0.2": ModelSpec("atasoglu/seda-v0.2", "032365c4fbe10411e3ae367b5f2e8eabb0711a82"),
    # Apache 2.0, 32 million parameters. Writes capitals and punctuation.
    "ufakzeka-kulak": ModelSpec(
        "ufakai/ufakzeka-kulak", "886194bb06f71460169cd741e1fd8ed515fd9d1c"
    ),
}
_SEDA_FILES = (
    "tokens.txt",
    "encoder.int8.onnx",
    "decoder.onnx",
    "joiner.int8.onnx",
    "lm/rnnlm.int8.onnx",
    "lm/2gram.fst",
)
_KULAK_FILES = (
    "sherpa-onnx-tdt/tokens.txt",
    "sherpa-onnx-tdt/encoder.int8.onnx",
    "sherpa-onnx-tdt/decoder.int8.onnx",
    "sherpa-onnx-tdt/joiner.int8.onnx",
)
_CHUNK_SECONDS = 1.28  # seda works in pieces of this length and drops an incomplete one

Audio = npt.NDArray[np.float32]


class SmallTranscriber:
    """One small model. Turkish only, one recording at a time, without a confidence."""

    def __init__(self, transcribe: Callable[[Audio], str], spec: ModelSpec) -> None:
        self._transcribe = transcribe
        self._spec = spec

    @property
    def model(self) -> ModelSpec:
        return self._spec

    def recognize(self, audios: Sequence[Audio], language: Language) -> list[Hypothesis]:
        """Transcribe 16 kHz mono waveforms.

        Raises:
            ValueError: If an audio is not usable or the language is not Turkish.
        """
        if language is not Language.TURKISH:
            raise ValueError(
                f"{self._spec.label} does not support {get_spec(language).display_name}"
            )
        for audio in audios:
            validate_audio(audio)
        return [Hypothesis(self._transcribe(audio).strip()) for audio in audios]


def load_small(name: str) -> SmallTranscriber:
    """Download and load a model of ``SMALL_MODELS``. It uses one thread of the processor."""
    from huggingface_hub import snapshot_download

    spec = SMALL_MODELS[name]
    files, load = {
        "seda-v0.2": (_SEDA_FILES, _load_seda),
        "ufakzeka-kulak": (_KULAK_FILES, _load_kulak),
    }[name]
    root = snapshot_download(spec.repo_id, revision=spec.revision, allow_patterns=list(files))
    return SmallTranscriber(load(Path(root)), spec)


def _load_seda(root: Path) -> Callable[[Audio], str]:
    """The mode that its author calls "balanced"."""
    import sherpa_onnx  # optional dependency, imported on use

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(root / "tokens.txt"),
        encoder=str(root / "encoder.int8.onnx"),
        decoder=str(root / "decoder.onnx"),
        joiner=str(root / "joiner.int8.onnx"),
        num_threads=1,
        decoding_method="modified_beam_search",
        max_active_paths=4,
        lm=str(root / "lm/rnnlm.int8.onnx"),
        lm_scale=0.6,
        lodr_fst=str(root / "lm/2gram.fst"),
        lodr_scale=-0.5,
    )
    silence = np.zeros(round((_CHUNK_SECONDS + 0.6) * WHISPER_SAMPLE_RATE), dtype=np.float32)

    def transcribe(audio: Audio) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(WHISPER_SAMPLE_RATE, audio)
        stream.accept_waveform(WHISPER_SAMPLE_RATE, silence)  # or the last word is lost
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream))

    return transcribe


def _load_kulak(root: Path) -> Callable[[Audio], str]:
    import sherpa_onnx  # optional dependency, imported on use

    folder = root / "sherpa-onnx-tdt"
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(folder / "tokens.txt"),
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        num_threads=1,
        model_type="nemo_transducer",
    )

    def transcribe(audio: Audio) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(WHISPER_SAMPLE_RATE, audio)
        recognizer.decode_stream(stream)
        return str(stream.result.text)

    return transcribe
