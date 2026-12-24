from __future__ import annotations

import math
import re
import sys
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.asr import engines
from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.confidence import ConfidenceRecorder, Hypothesis
from polyglotspeech.asr.engines import (
    CTRANSLATE2,
    ENGINE_FILES,
    TRANSCRIBE_CPP,
    TRANSFORMERS,
    CTranslate2Transcriber,
    TranscribeCppTranscriber,
    has_files,
    load_engine,
)
from polyglotspeech.asr.router import LanguageRouter
from polyglotspeech.asr.whisper import WHISPER_MODELS, ModelSpec
from polyglotspeech.languages import Language
from tests.fakes import ScriptedTranscriber

PL, EN, TR = Language.POLISH, Language.ENGLISH, Language.TURKISH
_SPEC = ModelSpec("example/converted", "c" * 40)
_PROMPT = ["<|startoftranscript|>", "<|tr|>", "<|transcribe|>", "<|notimestamps|>"]


def _audio(seconds: float) -> npt.NDArray[np.float32]:
    return np.full(round(seconds * 16_000), 0.1, dtype=np.float32)


def test_every_converted_file_is_pinned_to_a_full_commit_hash() -> None:
    known = {*WHISPER_MODELS.values(), *COHERE_MODELS.values()}
    for files in ENGINE_FILES.values():
        assert set(files) <= known
        for converted in files.values():
            assert re.fullmatch(r"[0-9a-f]{40}", converted.spec.revision)


def test_which_engine_can_run_which_model() -> None:
    cohere = COHERE_MODELS["cohere-transcribe-2"]
    assert has_files(TRANSFORMERS, cohere)
    assert has_files(TRANSCRIBE_CPP, cohere)
    assert not has_files(CTRANSLATE2, cohere)
    assert has_files(CTRANSLATE2, WHISPER_MODELS["bitig-large-v1"])


def test_the_text_of_a_hypothesis_stays_out_of_logs() -> None:
    assert "secret" not in repr(Hypothesis("secret", 0.5))


def test_the_recorder_averages_the_chosen_tokens_until_the_end() -> None:
    torch = pytest.importorskip("torch")
    end = 2
    recorder = ConfidenceRecorder(end)
    # The first row ends after two tokens, so its third step must not count.
    steps = [
        [[0.5, 0.25, 0.25], [0.8, 0.1, 0.1]],
        [[0.1, 0.1, 0.8], [0.5, 0.3, 0.2]],
        [[1.0, 0.0, 0.0], [0.2, 0.2, 0.6]],
    ]
    for step in steps:
        scores = torch.tensor(step).log()
        assert recorder(None, scores) is scores  # decoding is not influenced

    assert recorder.confidences() == pytest.approx(
        [math.sqrt(0.5 * 0.8), (0.8 * 0.5 * 0.6) ** (1 / 3)]
    )


class _Tokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        assert tokens == _PROMPT
        return [1, 2, 3, 4]

    def decode(self, tokens: list[int], skip_special_tokens: bool) -> str:
        assert skip_special_tokens
        return " " + " ".join(map(str, tokens))


class _Processor:
    tokenizer = _Tokenizer()

    def feature_extractor(
        self, audios: list[Any], sampling_rate: int, return_tensors: str
    ) -> SimpleNamespace:
        assert (sampling_rate, return_tensors) == (16_000, "np")
        return SimpleNamespace(input_features=np.zeros((len(audios), 128, 3000)))


class _CTranslate2Model:
    """Answers with prepared tokens and scores, and keeps the options it was given."""

    def __init__(self, *answers: tuple[list[int], float]) -> None:
        self._answers = answers
        self.options: dict[str, Any] = {}

    def generate(self, features: Any, prompts: list[list[int]], **options: Any) -> list[Any]:
        assert features.dtype == np.float32
        assert prompts == [[1, 2, 3, 4]] * len(self._answers)
        self.options = options
        return [SimpleNamespace(sequences_ids=[t], scores=[s]) for t, s in self._answers]


@pytest.fixture
def ctranslate2(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The package is not installed for unit tests; the smoke test runs the real one."""
    package = SimpleNamespace(
        StorageView=SimpleNamespace(from_array=lambda array: array), models=SimpleNamespace()
    )
    monkeypatch.setitem(sys.modules, "ctranslate2", package)
    return package


def test_ctranslate2_decodes_greedily_and_reports_a_confidence(
    ctranslate2: SimpleNamespace,
) -> None:
    # Two tokens and the end token with log probabilities of -0.3 in total: -0.15 per token.
    model = _CTranslate2Model(([7, 8], -0.15), ([], 0.0))
    transcriber = CTranslate2Transcriber(model, _Processor(), _SPEC, "cpu", "fp32")

    spoken, silent = transcriber.recognize([_audio(1), _audio(2)], TR)

    assert (spoken.text, silent.text) == ("7 8", "")
    assert spoken.confidence == pytest.approx(math.exp(-0.1))
    assert silent.confidence is None
    assert model.options == {"beam_size": 1, "max_length": 444, "return_scores": True}
    assert (transcriber.model, transcriber.device, transcriber.precision) == (_SPEC, "cpu", "fp32")
    assert transcriber.transcribe([], TR) == []


def test_detected_languages_are_limited_to_ours(ctranslate2: SimpleNamespace) -> None:
    found = [("<|cs|>", 0.5), ("<|pl|>", 0.3), ("<|en|>", 0.1), ("<|tr|>", 0.1)]
    model = SimpleNamespace(detect_language=lambda features: [found] * len(features))
    transcriber = CTranslate2Transcriber(model, _Processor(), _SPEC, "cpu", "fp32")
    (scores,) = transcriber.language_probabilities([_audio(1)])
    assert scores == pytest.approx({Language.POLISH: 0.6, Language.ENGLISH: 0.2, TR: 0.2})


def test_ctranslate2_refuses_audio_that_would_be_cut() -> None:
    transcriber = CTranslate2Transcriber(None, None, _SPEC, "cpu", "fp32")
    with pytest.raises(ValueError, match="at most 30 s"):
        transcriber.recognize([_audio(30.1)], TR)


def test_ctranslate2_loads_only_the_pinned_files(
    ctranslate2: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    transformers = pytest.importorskip("transformers")
    downloads: list[dict[str, Any]] = []
    loaded: list[tuple[str, dict[str, Any]]] = []

    def download(repo_id: str, **options: Any) -> str:
        downloads.append({"repo": repo_id, **options})
        return "cache"

    ctranslate2.models.Whisper = lambda path, **options: loaded.append((path, options))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(
        transformers.WhisperProcessor, "from_pretrained", lambda *_, **__: _Processor()
    )
    bitig = WHISPER_MODELS["bitig-large-v1"]

    transcriber = load_engine(CTRANSLATE2, bitig, device="cpu")

    assert downloads == [
        {
            "repo": bitig.repo_id,
            "revision": bitig.revision,
            "allow_patterns": [
                "ct2/config.json",
                "ct2/model.bin",
                "ct2/vocabulary.json",
                "ct2/vocabulary.txt",
            ],
        }
    ]
    ((path, options),) = loaded
    assert path.endswith("ct2")
    assert options == {"device": "cpu", "compute_type": "float32"}
    assert transcriber.precision == "fp32"


class _TruncatedError(RuntimeError):
    def __init__(self, text: str) -> None:
        self.partial_result = SimpleNamespace(text=text)


class _Session:
    def __init__(self, *texts: str | _TruncatedError) -> None:
        self._texts = list(texts)
        self.options: list[dict[str, Any]] = []

    def run(self, audio: Any, **options: Any) -> SimpleNamespace:
        self.options.append(options)
        answer = self._texts.pop(0)
        if isinstance(answer, _TruncatedError):
            raise answer
        return SimpleNamespace(text=answer)


@pytest.fixture
def transcribe_cpp(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    package = SimpleNamespace(
        OutputTruncated=_TruncatedError, WhisperRunOptions=lambda **options: options
    )
    monkeypatch.setitem(sys.modules, "transcribe_cpp", package)
    return package


def test_transcribe_cpp_keeps_the_text_of_a_loop(transcribe_cpp: SimpleNamespace) -> None:
    session = _Session(" Dzień dobry. ", _TruncatedError("nie nie nie"))
    transcriber = TranscribeCppTranscriber(session, {"x": 1}, (PL,), _SPEC, "cpu", "fp32")

    texts = transcriber.recognize([_audio(1), _audio(1)], PL)

    assert texts == [Hypothesis("Dzień dobry."), Hypothesis("nie nie nie")]
    assert session.options == [{"language": "pl", "x": 1}] * 2
    with pytest.raises(ValueError, match="does not support Turkish"):
        transcriber.recognize([_audio(1)], TR)


@pytest.mark.parametrize(
    ("model", "device", "backend", "option"),
    [
        (
            WHISPER_MODELS["large-v3"],
            "cuda",
            "cuda",
            {"family": {"temperature": 0.0, "temperature_inc": 0.0}},
        ),
        (COHERE_MODELS["cohere-transcribe-2"], "cpu", "cpu", {"transcript_style": "verbatim"}),
    ],
)
def test_transcribe_cpp_loads_a_pinned_file_on_the_requested_device(
    transcribe_cpp: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    model: ModelSpec,
    device: str,
    backend: str,
    option: dict[str, Any],
) -> None:
    files = ENGINE_FILES[TRANSCRIBE_CPP][model]
    session = _Session("text")
    loaded: list[tuple[str, str]] = []

    def load(path: str, backend: str) -> SimpleNamespace:
        loaded.append((path, backend))
        return SimpleNamespace(session=lambda: session)

    transcribe_cpp.Model = load
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, name, revision: f"{repo_id}@{revision}/{name}",
    )

    transcriber = load_engine(TRANSCRIBE_CPP, model, device=device)

    assert loaded == [(f"{files.spec.repo_id}@{files.spec.revision}/{files.path}", backend)]
    assert transcriber.precision == ("fp16" if device == "cuda" else "fp32")
    transcriber.transcribe([_audio(1)], PL)
    assert session.options == [{"language": "pl", "timestamps": "none", **option}]


def test_transcribe_cpp_refuses_a_precision_its_file_does_not_have(
    transcribe_cpp: SimpleNamespace,
) -> None:
    with pytest.raises(ValueError, match="computes in fp16"):
        load_engine(TRANSCRIBE_CPP, WHISPER_MODELS["large-v3"], device="cuda", precision="fp32")


def test_missing_cuda_libraries_are_left_to_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engines, "find_spec", lambda name: None)
    engines._load_cuda_12()


def test_the_router_sends_each_language_to_its_model() -> None:
    polish, turkish = ScriptedTranscriber(["Tak."]), ScriptedTranscriber(["Evet."])
    router = LanguageRouter({PL: polish, TR: turkish})

    assert router.recognize([_audio(1)], TR) == [Hypothesis("Evet.")]
    assert router.recognize([_audio(1)], PL) == [Hypothesis("Tak.")]
    assert (polish.batches, turkish.batches) == ([(1, PL)], [(1, TR)])
    with pytest.raises(ValueError, match="No model for English"):
        router.recognize([_audio(1)], EN)
