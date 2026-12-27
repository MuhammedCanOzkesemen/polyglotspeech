"""Text while somebody still speaks: the sound so far is transcribed again and again.

The settings are the ones that were confirmed on new recordings (docs/live-text.md). They were
measured in Polish, with one model and on a GPU, so nothing else may use them.
"""

from __future__ import annotations

from polyglotspeech.asr.whisper import Recognizer
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.pipeline.speech import SpeechDetector

LIVE_LANGUAGES = (Language.POLISH,)
LIVE_MODEL = "cohere-transcribe-2"
LIVE_EVERY_SECONDS = 2.0  # of new sound between two attempts
LIVE_UNTIL_SECONDS = 30.0  # the longest recording of the measurement; every attempt hears it all
_LIMITS = AudioLimits(max_seconds=LIVE_UNTIL_SECONDS + 1.0)  # the clock of the page is not exact


class LiveText:
    """Reads the beginning of a recording. Keeps nothing, and has no part in the final text."""

    def __init__(self, recognizer: Recognizer, detector: SpeechDetector) -> None:
        """``detector`` only decides whether somebody speaks (``DetectionMode.GATE``)."""
        self._recognizer = recognizer
        self._detector = detector

    def read(self, recording: bytes, language: Language) -> str:
        """The text so far; empty if nobody has spoken yet.

        Raises:
            AudioError: If the recording cannot be used, or is longer than live text goes.
        """
        audio = read_recording(recording, _LIMITS)
        if not self._detector.detect(audio):
            return ""
        return self._recognizer.recognize([audio], language)[0].text
