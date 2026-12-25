"""From a recording to checked text: the core that the command line, API and demo share."""

from polyglotspeech.pipeline.audio import (
    DEFAULT_LIMITS,
    AudioError,
    AudioLimits,
    read_recording,
)
from polyglotspeech.pipeline.checks import OutputWarning, check_output
from polyglotspeech.pipeline.core import SpeechOnly, SpeechPipeline, Transcription
from polyglotspeech.pipeline.speech import (
    Segment,
    SileroDetector,
    SpeechDetector,
    SpeechSettings,
)

__all__ = [
    "DEFAULT_LIMITS",
    "AudioError",
    "AudioLimits",
    "OutputWarning",
    "Segment",
    "SileroDetector",
    "SpeechDetector",
    "SpeechOnly",
    "SpeechPipeline",
    "SpeechSettings",
    "Transcription",
    "check_output",
    "read_recording",
]
