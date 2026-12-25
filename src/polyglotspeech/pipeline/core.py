"""The complete path from a recording to checked text, with the time of every stage."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import Hypothesis, join_hypotheses
from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, Recognizer
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import DEFAULT_LIMITS, AudioLimits, read_recording
from polyglotspeech.pipeline.checks import OutputWarning, check_output
from polyglotspeech.pipeline.speech import (
    Piece,
    SoundJudge,
    SpeechDetector,
    at_level,
    find_speech,
    is_short,
    join_segments,
    needs_confirmation,
)
from polyglotspeech.text import normalize


@dataclass(frozen=True, slots=True)
class Transcription:
    """Result of one recording. The text is left out of ``repr``, so it cannot reach a log."""

    text: str = field(repr=False)
    language: Language
    audio_seconds: float
    speech_seconds: float
    pieces: int
    warnings: tuple[OutputWarning, ...]
    stage_seconds: dict[str, float]
    confidence: float | None = None  # of the least certain piece; no threshold is set yet

    @property
    def speech_found(self) -> bool:
        return self.pieces > 0

    @property
    def total_seconds(self) -> float:
        """Processing time from the received bytes to the checked text."""
        return sum(self.stage_seconds.values())


class SpeechPipeline:
    """Reads, detects speech, transcribes and checks. Keeps nothing between recordings.

    The caller decides how many recordings are processed at the same time.
    """

    def __init__(
        self,
        recognizer: Recognizer,
        detector: SpeechDetector,
        limits: AudioLimits = DEFAULT_LIMITS,
        sound_check: SoundJudge | None = None,
    ) -> None:
        """``sound_check`` judges short speech before the model hears it, in
        `SpeechSettings.confirm_languages`. It replaces a second transcription."""
        self._recognizer = recognizer
        self._detector = detector
        self._limits = limits
        self._sound_check = sound_check

    def transcribe(self, recording: bytes, language: Language) -> Transcription:
        """Transcribe an encoded recording. Without speech the model is not called.

        Raises:
            AudioError: If the recording cannot be used.
        """
        stages: dict[str, float] = {}

        @contextmanager
        def stage(name: str) -> Iterator[None]:
            start = time.perf_counter()
            yield
            stages[name] = time.perf_counter() - start

        with stage("read"):
            audio = read_recording(recording, self._limits)
            if (level := self._detector.settings.model_level_dbfs) is not None:
                audio = at_level(audio, level)
        with stage("detect_speech"):
            pieces = find_speech(self._detector, audio)
            confirmed = self._sounds_like_speech(audio, pieces, language)
        hypotheses: list[Hypothesis] = []
        second_attempt = False
        with stage("transcribe"):
            if pieces and confirmed:
                clips = [audio[piece.start : piece.end] for piece in pieces]
                hypotheses = self._recognizer.recognize(clips, language)
                if self._sound_check is None and needs_confirmation(
                    pieces, self._detector.settings, language
                ):
                    confirmed = self._confirm(hypotheses, audio, pieces, language)
                if self._detector.settings.retry_empty and not _words(hypotheses, language):
                    speech = join_segments(self._detector.detect(audio), self._detector.settings)
                    if speech != pieces:  # otherwise the model would hear the same again
                        clips = [audio[piece.start : piece.end] for piece in speech]
                        pieces, hypotheses = speech, self._recognizer.recognize(clips, language)
                        second_attempt = bool(_words(hypotheses, language))
        with stage("check"):
            if not confirmed:
                hypotheses = []
            found = {
                warning
                for piece, hypothesis in zip(pieces, hypotheses, strict=confirmed)
                for warning in check_output(hypothesis.text, piece.speech_seconds, language)
            }
            speech_seconds = sum(piece.speech_seconds for piece in pieces)
            if is_short(pieces, self._detector.settings):
                found.add(OutputWarning.SHORT_SPEECH)
            if second_attempt:
                found.add(OutputWarning.SECOND_ATTEMPT)
            if not confirmed:
                found = {OutputWarning.UNCONFIRMED}
        joined = join_hypotheses(hypotheses)
        return Transcription(
            text=joined.text,
            language=language,
            audio_seconds=audio.size / WHISPER_SAMPLE_RATE,
            speech_seconds=speech_seconds,
            pieces=len(pieces),
            warnings=tuple(warning for warning in OutputWarning if warning in found),
            stage_seconds=stages,
            confidence=joined.confidence,
        )

    def _sounds_like_speech(
        self, audio: npt.NDArray[np.float32], pieces: Sequence[Piece], language: Language
    ) -> bool:
        settings = self._detector.settings
        if (
            self._sound_check is None
            or language not in settings.confirm_languages
            or not is_short(pieces, settings)
        ):
            return True
        return self._sound_check.is_speech(audio, pieces)

    def _confirm(
        self,
        hypotheses: Sequence[Hypothesis],
        audio: npt.NDArray[np.float32],
        pieces: Sequence[Piece],
        language: Language,
    ) -> bool:
        """Whether the model writes the same words with more of the recording around them."""
        words = _words(hypotheses, language)
        if not words:
            return True  # nothing was invented
        more = round(self._detector.settings.confirm_padding_seconds * WHISPER_SAMPLE_RATE)
        clips = [audio[max(0, piece.start - more) : piece.end + more] for piece in pieces]
        return _words(self._recognizer.recognize(clips, language), language) == words


def _words(hypotheses: Sequence[Hypothesis], language: Language) -> str:
    return normalize(join_hypotheses(hypotheses).text, language)


class SpeechOnly:
    """Gives a model only the speech in each recording, divided as the pipeline divides it.

    For evaluation: it works on batches of decoded audio, where the pipeline takes one file.
    """

    def __init__(self, recognizer: Recognizer, detector: SpeechDetector) -> None:
        self._recognizer = recognizer
        self._detector = detector

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Transcribe a batch. A recording without speech has an empty text."""
        pieces = [find_speech(self._detector, audio) for audio in audios]
        clips = [
            audio[piece.start : piece.end]
            for audio, found in zip(audios, pieces, strict=True)
            for piece in found
        ]
        hypotheses = iter(self._recognizer.recognize(clips, language) if clips else [])
        return [join_hypotheses([next(hypotheses) for _ in found]) for found in pieces]
