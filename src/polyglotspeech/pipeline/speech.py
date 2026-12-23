"""Find speech in a recording and divide it into pieces for the model.

Whisper writes text even when nobody speaks (docs/hallucination-plan.md), so audio without
speech must not reach it. The settings are fixed in that plan.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class SpeechSettings:
    """When a sound counts as speech, and how speech is cut."""

    threshold: float = 0.5
    min_speech_seconds: float = 0.25
    padding_seconds: float = 0.3  # on both sides, so beginnings and endings survive
    max_pause_seconds: float = 2.0  # a longer pause starts a new piece
    max_piece_seconds: float = 30.0  # one Whisper window


DEFAULT_SETTINGS = SpeechSettings()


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

    Use :meth:`load`. The constructor takes the model and the function that turns its
    probabilities into timestamps, which keeps the class testable.
    """

    def __init__(
        self,
        model: Any,
        find_timestamps: Callable[..., list[dict[str, int]]],
        settings: SpeechSettings = DEFAULT_SETTINGS,
    ) -> None:
        self._model = model
        self._find_timestamps = find_timestamps
        self._settings = settings
        # The model keeps a state between audio chunks: two requests must not share it.
        self._lock = threading.Lock()

    @classmethod
    def load(cls, settings: SpeechSettings = DEFAULT_SETTINGS) -> SileroDetector:
        """Load the detector. It runs on the CPU."""
        import torch  # optional dependency, imported on use

        # Importing silero_vad limits PyTorch to one thread for the whole process, which would
        # slow down speech recognition on a CPU.
        threads = torch.get_num_threads()
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        finally:
            torch.set_num_threads(threads)
        return cls(load_silero_vad(), get_speech_timestamps, settings)

    @property
    def settings(self) -> SpeechSettings:
        return self._settings

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        """Return the speech segments in order; an empty list means no speech."""
        import torch  # optional dependency, imported on use

        settings = self._settings
        with self._lock, torch.inference_mode():
            found = self._find_timestamps(
                torch.tensor(audio),
                self._model,
                threshold=settings.threshold,
                sampling_rate=WHISPER_SAMPLE_RATE,
                min_speech_duration_ms=round(settings.min_speech_seconds * 1000),
                max_speech_duration_s=settings.max_piece_seconds,
                speech_pad_ms=round(settings.padding_seconds * 1000),
            )
        return [Segment(int(item["start"]), int(item["end"])) for item in found]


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
