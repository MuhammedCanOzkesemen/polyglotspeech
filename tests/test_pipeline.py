from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.whisper import WHISPER_MODELS, AdapterSpec, ModelSpec
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DETECTION_SETTINGS,
    AudioError,
    DetectionMode,
    OutputWarning,
    Segment,
    SileroDetector,
    SpeechOnly,
    SpeechPipeline,
    SpeechSettings,
    Transcription,
    check_output,
)
from polyglotspeech.pipeline.speech import Piece
from tests.conftest import encode_wav
from tests.fakes import ScriptedTranscriber

PL, EN, TR = Language.POLISH, Language.ENGLISH, Language.TURKISH
RATE = 16_000


class FixedDetector:
    """Reports the same speech for every recording."""

    settings = SpeechSettings()

    def __init__(self, *seconds: tuple[float, float]) -> None:
        self._segments = [Segment(round(a * RATE), round(b * RATE)) for a, b in seconds]

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        return self._segments


class RecordingTranscriber(ScriptedTranscriber):
    """Also keeps the length of the audio it receives."""

    seconds: tuple[float, ...] = ()

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        self.seconds = tuple(audio.size / RATE for audio in audios)
        return super().transcribe(audios, language)


def test_only_speech_reaches_the_model() -> None:
    transcriber = RecordingTranscriber(["Dzień dobry.", "Do widzenia."])
    pipeline = SpeechPipeline(transcriber, FixedDetector((1, 3), (8, 9.5)))

    result = pipeline.transcribe(encode_wav(12.0), PL)

    assert result.text == "Dzień dobry. Do widzenia."
    assert transcriber.batches == [(2, PL)]
    assert transcriber.seconds == (2.0, 1.5)
    assert (result.audio_seconds, result.speech_seconds, result.pieces) == (12.0, 3.5, 2)
    assert result.speech_found
    assert result.warnings == ()


def test_the_model_is_not_called_without_speech() -> None:
    transcriber = ScriptedTranscriber(["Dziękuję."])

    result = SpeechPipeline(transcriber, FixedDetector()).transcribe(encode_wav(2.0), PL)

    assert (result.text, result.speech_found, result.warnings) == ("", False, ())
    assert transcriber.batches == []


def test_every_stage_is_timed() -> None:
    pipeline = SpeechPipeline(ScriptedTranscriber(["Evet."]), FixedDetector((0, 1)))
    result = pipeline.transcribe(encode_wav(1.0), TR)
    assert list(result.stage_seconds) == ["read", "detect_speech", "transcribe", "check"]
    assert result.total_seconds == sum(result.stage_seconds.values()) > 0


def test_the_text_does_not_appear_in_repr() -> None:
    pipeline = SpeechPipeline(ScriptedTranscriber(["secret words"]), FixedDetector((0, 1)))
    assert "secret" not in repr(pipeline.transcribe(encode_wav(1.0), EN))


def test_unusable_audio_is_reported() -> None:
    with pytest.raises(AudioError):
        SpeechPipeline(ScriptedTranscriber([]), FixedDetector()).transcribe(b"", PL)


def test_warnings_of_all_pieces_are_combined_once_and_the_text_is_kept() -> None:
    texts = ["Nie, nie, nie, nie.", "Nie, nie, nie, nie.", "..."]
    detector = FixedDetector((0, 2), (5, 7), (10, 12))
    result = SpeechPipeline(ScriptedTranscriber(texts), detector).transcribe(encode_wav(12.0), PL)
    assert result.warnings == (OutputWarning.NO_TEXT, OutputWarning.REPETITION)
    assert result.text == " ".join(texts)


def test_a_short_answer_has_to_be_checked() -> None:
    detector = FixedDetector((1, 1.8))
    detector.settings = SpeechSettings(short_seconds=1.5)
    pipeline = SpeechPipeline(ScriptedTranscriber(["Evet."]), detector)
    result = pipeline.transcribe(encode_wav(3.0), TR)
    assert (result.text, result.warnings) == ("Evet.", (OutputWarning.SHORT_SPEECH,))


def _short_sound(
    probability: float, *texts: str, confirm_below: float = 0.98
) -> tuple[Transcription, RecordingTranscriber]:
    detector = FixedDetector()
    detector._segments = [Segment(RATE, 2 * RATE, probability)]
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    detector.settings = replace(settings, confirm_below=confirm_below)
    transcriber = RecordingTranscriber(texts)
    return SpeechPipeline(transcriber, detector).transcribe(encode_wav(4.0), EN), transcriber


def test_text_that_changes_with_the_second_look_is_withheld() -> None:
    result, transcriber = _short_sound(0.7, "And.", "")
    assert (result.text, result.warnings) == ("", (OutputWarning.UNCONFIRMED,))
    assert (result.speech_found, result.confidence) == (True, None)
    assert transcriber.seconds == (1.6,)  # 0.3 s more on both sides


def test_an_unclear_answer_that_stays_the_same_is_kept() -> None:
    result, transcriber = _short_sound(0.7, "Yes.", "yes")
    assert (result.text, result.warnings) == ("Yes.", (OutputWarning.SHORT_SPEECH,))
    assert len(transcriber.batches) == 2


def test_a_clear_answer_is_transcribed_once() -> None:
    result, transcriber = _short_sound(0.99, "Yes.")
    assert result.text == "Yes."
    assert len(transcriber.batches) == 1


def test_without_the_option_unclear_speech_is_transcribed_once_and_shown() -> None:
    preset = DETECTION_SETTINGS[DetectionMode.ANSWERS].confirm_below
    result, transcriber = _short_sound(0.7, "Yes.", confirm_below=preset)
    assert (result.text, result.warnings) == ("Yes.", (OutputWarning.SHORT_SPEECH,))
    assert len(transcriber.batches) == 1


class _Judge:
    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked = 0

    def is_speech(self, audio: npt.NDArray[np.float32], pieces: Sequence[Piece]) -> bool:
        self.asked += 1
        return self.answer


def _judged(
    judge: _Judge, language: Language = PL, seconds: float = 1.0
) -> tuple[Transcription, RecordingTranscriber]:
    detector = FixedDetector()
    detector._segments = [Segment(RATE, round((1 + seconds) * RATE), 0.7)]
    detector.settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    transcriber = RecordingTranscriber(["Tak."])
    pipeline = SpeechPipeline(transcriber, detector, sound_check=judge)
    return pipeline.transcribe(encode_wav(6.0), language), transcriber


def test_the_sound_check_keeps_an_unclear_word_without_a_second_look() -> None:
    result, transcriber = _judged(_Judge(True))
    assert (result.text, result.warnings) == ("Tak.", (OutputWarning.SHORT_SPEECH,))
    assert len(transcriber.batches) == 1


def test_the_model_never_hears_a_sound_that_is_no_speech() -> None:
    result, transcriber = _judged(_Judge(False))
    assert (result.text, result.warnings) == ("", (OutputWarning.UNCONFIRMED,))
    assert (result.speech_found, result.confidence) == (True, None)
    assert transcriber.batches == []


def test_the_sound_check_is_not_asked_about_sentences_or_turkish() -> None:
    judge = _Judge(False)
    assert _judged(judge, seconds=3.0)[0].text == "Tak."
    assert _judged(judge, TR)[0].text == "Tak."
    assert judge.asked == 0


def test_batches_are_reduced_to_speech_and_joined_again() -> None:
    transcriber = RecordingTranscriber(["Dzień", "dobry.", "Do", "widzenia."])
    model = SpeechOnly(transcriber, FixedDetector((1, 3), (8, 9.5)))
    audio = np.zeros(12 * RATE, dtype=np.float32)

    texts = [hypothesis.text for hypothesis in model.recognize([audio, audio], PL)]

    assert texts == ["Dzień dobry.", "Do widzenia."]
    assert transcriber.batches == [(4, PL)]
    assert transcriber.seconds == (2.0, 1.5) * 2


def test_recordings_without_speech_have_no_text_and_never_reach_the_model() -> None:
    transcriber = ScriptedTranscriber(["Dziękuję."])
    silent = SpeechOnly(transcriber, FixedDetector())
    (hypothesis,) = silent.recognize([np.zeros(RATE, dtype=np.float32)], PL)
    assert (hypothesis.text, hypothesis.confidence) == ("", None)
    assert transcriber.batches == []


@pytest.mark.parametrize(
    ("text", "seconds", "expected"),
    [
        ("Evet.", 0.9, []),  # a short answer with its padding
        ("Bugün hava çok güzel.", 2.0, []),
        ("", 2.0, [OutputWarning.NO_TEXT]),
        ("...", 2.0, [OutputWarning.NO_TEXT]),
        ("Dziękuję.", 19.4, [OutputWarning.TOO_FEW_WORDS]),  # speech replaced by a phrase
        ("one two three four five six", 1.0, [OutputWarning.TOO_MANY_WORDS]),
        ("no no no", 1.0, [OutputWarning.REPETITION]),
        ("!!!!!!!!", 1.0, [OutputWarning.REPETITION, OutputWarning.NO_TEXT]),
        ("これは テスト です", 1.0, [OutputWarning.OTHER_ALPHABET]),
        ("The angle \u03b1 is small.", 1.0, []),  # one symbol is no other alphabet
        ("Şu 5 m² çok güzel, naïve ñ.", 2.0, []),
    ],
)
def test_check_output(text: str, seconds: float, expected: list[OutputWarning]) -> None:
    assert check_output(text, seconds, EN) == expected


@pytest.fixture
def loaded_models(monkeypatch: pytest.MonkeyPatch) -> list[ModelSpec]:
    """Replace both models of the command line; record which speech model was requested."""
    requested: list[ModelSpec] = []

    def load(
        device: str | None,
        adapter: AdapterSpec | None,
        model: ModelSpec,
        precision: str | None,
        engine: str,
    ) -> ScriptedTranscriber:
        requested.append(model)
        return ScriptedTranscriber(["Ne, ne, ne, ne?"])

    monkeypatch.setattr(cli, "_load_transcriber", load)
    monkeypatch.setattr(SileroDetector, "load", lambda: FixedDetector((0, 2)))
    return requested


def test_transcribe_command(
    tmp_path: Path, loaded_models: list[ModelSpec], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "recording.wav"
    path.write_bytes(encode_wav(2.0))

    assert cli.main(["transcribe", str(path), "--lang", "tr"]) == cli.EXIT_OK

    output = capsys.readouterr()
    assert output.out == "Ne, ne, ne, ne?\n"
    assert output.err == "warning: repetition\n"
    assert loaded_models == [WHISPER_MODELS["large-v3"]]


def test_transcribe_command_as_json(
    tmp_path: Path, loaded_models: list[ModelSpec], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "recording.wav"
    path.write_bytes(encode_wav(2.0))
    argv = ["transcribe", str(path), "--lang", "tr", "--model", "large-v3-turbo", "--json"]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(capsys.readouterr().out)
    assert (report["text"], report["warnings"]) == ("Ne, ne, ne, ne?", ["repetition"])
    assert report["speech_found"] is True
    assert report["total_seconds"] > 0
    assert loaded_models == [WHISPER_MODELS["large-v3-turbo"]]


def test_transcribe_command_reports_missing_speech(
    tmp_path: Path,
    loaded_models: list[ModelSpec],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(SileroDetector, "load", FixedDetector)
    path = tmp_path / "recording.wav"
    path.write_bytes(encode_wav(2.0))

    assert cli.main(["transcribe", str(path), "--lang", "pl"]) == cli.EXIT_OK
    assert "No speech detected" in capsys.readouterr().err


@pytest.mark.parametrize("content", [None, b"not audio"], ids=["missing", "not audio"])
def test_transcribe_command_refuses_a_bad_file_before_loading_a_model(
    tmp_path: Path,
    loaded_models: list[ModelSpec],
    capsys: pytest.CaptureFixture[str],
    content: bytes | None,
) -> None:
    path = tmp_path / "recording.wav"
    if content is not None:
        path.write_bytes(content)

    assert cli.main(["transcribe", str(path), "--lang", "pl"]) == cli.EXIT_DATA_ERROR
    assert "error:" in capsys.readouterr().err
    assert loaded_models == []


def test_transcribe_command_uses_cohere_only_for_its_languages(
    tmp_path: Path, loaded_models: list[ModelSpec], capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "recording.wav"
    path.write_bytes(encode_wav(2.0))
    argv = ["transcribe", str(path), "--model", "cohere-transcribe-2", "--lang"]

    assert cli.main([*argv, "tr"]) == cli.EXIT_USAGE_ERROR
    assert "cohere-transcribe-2 does not support Turkish" in capsys.readouterr().err
    assert loaded_models == []

    assert cli.main([*argv, "pl"]) == cli.EXIT_OK
    assert loaded_models == [COHERE_MODELS["cohere-transcribe-2"]]


class RepairDetector(FixedDetector):
    def __init__(self, *seconds: tuple[float, float], **repairs: Any) -> None:
        super().__init__(*seconds)
        self.settings = replace(DETECTION_SETTINGS[DetectionMode.ANSWERS], **repairs)


def test_the_repairs_are_off_in_every_mode() -> None:
    for settings in DETECTION_SETTINGS.values():
        assert settings.model_level_dbfs is None
        assert not settings.retry_empty


def test_an_empty_answer_gets_a_second_attempt_with_the_speech_alone() -> None:
    model = RecordingTranscriber(["", "Włącz światło."])
    pipeline = SpeechPipeline(model, RepairDetector((1, 3), retry_empty=True))
    result = pipeline.transcribe(encode_wav(6.0), PL)
    assert (result.text, result.warnings) == ("Włącz światło.", (OutputWarning.SECOND_ATTEMPT,))
    assert len(model.batches) == 2
    assert model.seconds == (2.0,)


@pytest.mark.parametrize(
    ("speech", "texts", "calls"),
    [
        ((1, 3), ["Tak."], 1),  # there is a text
        ((1, 2), ["", "never"], 1),  # short speech was already heard alone
        ((1, 3), ["", ""], 2),  # nothing the second time either, and no third attempt
    ],
)
def test_other_answers_get_no_second_attempt(
    speech: tuple[float, float], texts: list[str], calls: int
) -> None:
    model = ScriptedTranscriber(texts)
    detector = RepairDetector(speech, retry_empty=True)
    result = SpeechPipeline(model, detector).transcribe(encode_wav(6.0), PL)
    assert len(model.batches) == calls
    assert OutputWarning.SECOND_ATTEMPT not in result.warnings


def test_the_model_can_hear_every_recording_equally_loud() -> None:
    heard: list[float] = []

    class Model(ScriptedTranscriber):
        def transcribe(
            self, audios: Sequence[npt.NDArray[np.float32]], language: Language
        ) -> list[str]:
            heard.extend(float(np.sqrt(np.mean(audio**2))) for audio in audios)
            return super().transcribe(audios, language)

    data = encode_wav(3.0)
    for level in (None, -30.0):
        detector = RepairDetector((0, 3), model_level_dbfs=level)
        SpeechPipeline(Model(["Tak."]), detector).transcribe(data, PL)
    assert heard[1] == pytest.approx(10 ** (-30 / 20), rel=0.01)
    assert heard[0] != pytest.approx(heard[1], rel=0.01)
