"""Find speech in a recording and divide it into pieces for the model.

Whisper writes text even when nobody speaks (docs/hallucination-plan.md), so audio without
speech must not reach it. The settings are fixed in that plan.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE
from polyglotspeech.languages import Language


@dataclass(frozen=True, slots=True)
class SpeechSettings:
    """When a sound counts as speech, and how speech is cut."""

    threshold: float = 0.5
    min_speech_seconds: float = 0.25
    padding_seconds: float = 0.3  # on both sides, so beginnings and endings survive
    max_pause_seconds: float = 2.0  # a longer pause starts a new piece; not measured yet
    max_piece_seconds: float = 30.0  # one Whisper window
    # The detector hears every recording at this loudness, because it misses quiet speech
    # (docs/voice-detection.md). The model still receives the original audio.
    level_dbfs: float | None = None
    # Give the model the whole recording if it contains speech and fits into one piece.
    whole_recording: bool = False
    # With less speech than this, the model gets only the speech. Cohere writes nothing for a single
    # word in a long quiet recording (docs/short-answers.md). Includes the padding.
    short_seconds: float = 0.0
    # Short speech that the detector is less sure of is transcribed a second time with more audio
    # around it. Off in every mode: it loses short Polish answers (docs/sound-check.md). Not
    # in Turkish: Whisper fills every recording up to 30 s, and invents the same text again.
    confirm_below: float = 0.0
    confirm_languages: tuple[Language, ...] = (Language.POLISH, Language.ENGLISH)
    confirm_padding_seconds: float = 0.3
    # Two repairs for short commands. Off in every mode until docs/short-commands-confirmation.md
    # has an answer. The model, too, hears every recording at this loudness.
    model_level_dbfs: float | None = None
    # If the model writes nothing for a recording with speech, it hears the speech alone once.
    retry_empty: bool = False


DEFAULT_SETTINGS = SpeechSettings()


class DetectionMode(StrEnum):
    """What the detector hears and what it removes."""

    TRIM = "trim"  # as measured in experiment C1
    LEVELED = "leveled"  # the same at a fixed loudness
    GATE = "gate"  # only decides whether somebody speaks, and removes nothing
    ANSWERS = "answers"  # the gate, which also hears short answers and cuts them out


DETECTION_SETTINGS = {
    DetectionMode.TRIM: DEFAULT_SETTINGS,
    DetectionMode.LEVELED: SpeechSettings(level_dbfs=-20.0),
    DetectionMode.GATE: SpeechSettings(level_dbfs=-20.0, whole_recording=True),
    DetectionMode.ANSWERS: SpeechSettings(
        level_dbfs=-20.0,
        whole_recording=True,
        min_speech_seconds=0.1,
        short_seconds=1.5,
    ),
}


@dataclass(frozen=True, slots=True)
class Segment:
    """Detected speech, as sample positions at 16 kHz. Includes the padding."""

    start: int
    end: int
    probability: float = 1.0  # the highest one of the detector

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / WHISPER_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class Piece:
    """Audio for one model call: one or more segments and the short pauses between them."""

    start: int
    end: int
    speech_seconds: float
    probability: float = 1.0


class SpeechDetector(Protocol):
    """Anything that finds speech in a 16 kHz mono waveform."""

    @property
    def settings(self) -> SpeechSettings: ...

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]: ...


class SoundJudge(Protocol):
    """Anything that tells short speech from other sounds of a person."""

    def is_speech(self, audio: npt.NDArray[np.float32], pieces: Sequence[Piece]) -> bool: ...


class SileroDetector:
    """Silero VAD (MIT). The model is part of the installed package, so nothing is downloaded.

    Use :meth:`load`. The constructor takes the function that returns one speech probability per
    chunk of 512 samples, which keeps the class testable.
    """

    def __init__(
        self,
        predict: Callable[[npt.NDArray[np.float32]], list[float]],
        settings: SpeechSettings = DEFAULT_SETTINGS,
    ) -> None:
        self._predict = predict
        self._settings = settings

    @classmethod
    def load(cls, settings: SpeechSettings = DEFAULT_SETTINGS) -> SileroDetector:
        """Load the detector. It runs on the CPU."""
        from polyglotspeech.pipeline.silero import load_network  # imports torch on use

        return cls(load_network(), settings)

    @property
    def settings(self) -> SpeechSettings:
        return self._settings

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        """Return the speech segments in order; an empty list means no speech."""
        from polyglotspeech.pipeline.silero import (  # imports torch on use
            CHUNK_SAMPLES,
            import_silero_vad,
        )

        settings = self._settings
        if settings.level_dbfs is not None:
            audio = at_level(audio, settings.level_dbfs)
        probabilities = self._predict(audio)
        found = import_silero_vad().utils_vad.get_speech_timestamps_from_probs(
            probabilities,
            sampling_rate=WHISPER_SAMPLE_RATE,
            threshold=settings.threshold,
            min_speech_duration_ms=round(settings.min_speech_seconds * 1000),
            max_speech_duration_s=settings.max_piece_seconds,
            speech_pad_ms=round(settings.padding_seconds * 1000),
            audio_length_samples=audio.size,
        )
        segments = []
        for item in found:
            start, end = int(item["start"]), int(item["end"])
            heard = probabilities[start // CHUNK_SAMPLES : -(-end // CHUNK_SAMPLES)]
            segments.append(Segment(start, end, max(heard)))
        return segments


def at_level(audio: npt.NDArray[np.float32], level_dbfs: float) -> npt.NDArray[np.float32]:
    """The recording at a fixed loudness (RMS), or as loud as possible without clipping."""
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0
    if rms == 0:
        return audio
    gain = min(10 ** (level_dbfs / 20) / rms, 1 / float(np.abs(audio).max()))
    return (audio * gain).astype(np.float32)


def find_speech(detector: SpeechDetector, audio: npt.NDArray[np.float32]) -> list[Piece]:
    """What the model should hear of a recording; an empty list means that nobody speaks."""
    settings = detector.settings
    pieces = join_segments(detector.detect(audio), settings)
    fits = audio.size <= settings.max_piece_seconds * WHISPER_SAMPLE_RATE
    speech = sum(piece.speech_seconds for piece in pieces)
    if pieces and settings.whole_recording and fits and speech >= settings.short_seconds:
        return [Piece(0, audio.size, speech, max(piece.probability for piece in pieces))]
    return pieces


def is_short(pieces: Sequence[Piece], settings: SpeechSettings) -> bool:
    """Whether there is speech, but no more than an answer of one or two words."""
    return bool(pieces) and sum(piece.speech_seconds for piece in pieces) < settings.short_seconds


def needs_confirmation(
    pieces: Sequence[Piece], settings: SpeechSettings, language: Language
) -> bool:
    """Whether the speech is so short and unclear that it may be a breath or a key."""
    if language not in settings.confirm_languages or not is_short(pieces, settings):
        return False
    return max(piece.probability for piece in pieces) < settings.confirm_below


def join_segments(
    segments: Sequence[Segment], settings: SpeechSettings = DEFAULT_SETTINGS
) -> list[Piece]:
    """Join neighbouring segments into pieces that fit into one model window.

    Context across a short pause helps the model; a long pause invites invented text.
    """
    longest = int(settings.max_piece_seconds * WHISPER_SAMPLE_RATE)
    # The padding on both sides of a pause belongs to the segments, not to the gap.
    gap = int((settings.max_pause_seconds - 2 * settings.padding_seconds) * WHISPER_SAMPLE_RATE)
    pieces: list[Piece] = []
    for segment in segments:
        last = pieces[-1] if pieces else None
        if last and segment.start - last.end <= gap and segment.end - last.start <= longest:
            speech = last.speech_seconds + segment.seconds
            probability = max(last.probability, segment.probability)
            pieces[-1] = Piece(last.start, segment.end, speech, probability)
            continue
        # The detector already cuts at the longest pause. This only guarantees the limit.
        for start in range(segment.start, segment.end, longest):
            end = min(start + longest, segment.end)
            seconds = (end - start) / WHISPER_SAMPLE_RATE
            pieces.append(Piece(start, end, seconds, segment.probability))
    return pieces
