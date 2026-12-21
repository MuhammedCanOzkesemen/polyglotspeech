"""Speech recognition. Loading a model requires the optional ``asr`` extra."""

from polyglotspeech.asr.whisper import (
    BASELINE_MODEL,
    DecodingConfig,
    ModelSpec,
    Transcriber,
    WhisperTranscriber,
    is_long_form,
    validate_audio,
)

__all__ = [
    "BASELINE_MODEL",
    "DecodingConfig",
    "ModelSpec",
    "Transcriber",
    "WhisperTranscriber",
    "is_long_form",
    "validate_audio",
]
