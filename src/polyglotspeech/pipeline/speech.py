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
        level_dbfs=-20.0, whole_recording=True, min_speech_seconds=0.1, short_seconds=1.5
    ),
}


@dataclass(frozen=True, slots=True)
class Segment:
    """Detected speech, as sample positions at 16 kHz. Includes the padding."""

    start: int
    end: int

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / WHISPER_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class Piece:
    """Audio for one model call: one or more segments and the short pauses between them."""

    start: int
    end: int
    speech_seconds: float


class SpeechDetector(Protocol):
    """Anything that finds speech in a 16 kHz mono waveform."""

    @property
    def settings(self) -> SpeechSettings: ...

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]: ...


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
        from polyglotspeech.pipeline.silero import import_silero_vad  # imports torch on use

        settings = self._settings
        if settings.level_dbfs is not None:
            audio = at_level(audio, settings.level_dbfs)
        found = import_silero_vad().utils_vad.get_speech_timestamps_from_probs(
            self._predict(audio),
            sampling_rate=WHISPER_SAMPLE_RATE,
            threshold=settings.threshold,
            min_speech_duration_ms=round(settings.min_speech_seconds * 1000),
            max_speech_duration_s=settings.max_piece_seconds,
            speech_pad_ms=round(settings.padding_seconds * 1000),
            audio_length_samples=audio.size,
        )
        return [Segment(int(item["start"]), int(item["end"])) for item in found]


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
        return [Piece(0, audio.size, speech)]
    return pieces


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
            pieces[-1] = Piece(last.start, segment.end, speech)
            continue
        # The detector already cuts at the longest pause. This only guarantees the limit.
        for start in range(segment.start, segment.end, longest):
            end = min(start + longest, segment.end)
            pieces.append(Piece(start, end, (end - start) / WHISPER_SAMPLE_RATE))
    return pieces
