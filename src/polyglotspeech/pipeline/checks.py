"""Signs that a transcript is wrong, found without knowing what was said.

A warning never changes or removes text: a short "Evet." or a real "no, no, no" must survive.
The checks cannot notice a plausible wrong sentence.
"""

from __future__ import annotations

from enum import StrEnum

from polyglotspeech.eval.errors import repeats_itself
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

# Words per second of detected speech, fixed in docs/hallucination-plan.md.
MIN_WORD_RATE = 0.5
MAX_WORD_RATE = 5.0


class OutputWarning(StrEnum):
    """Why a transcript should be read with care."""

    NO_TEXT = "no_text"  # speech was detected, but the model wrote nothing
    REPETITION = "repetition"
    TOO_FEW_WORDS = "too_few_words"  # speech may be missing
    TOO_MANY_WORDS = "too_many_words"  # text may be invented


def check_output(text: str, speech_seconds: float, language: Language) -> list[OutputWarning]:
    """Check the text of one piece of audio that contains speech."""
    normalized = normalize(text, language)
    warnings = []
    if repeats_itself(normalized, text):
        warnings.append(OutputWarning.REPETITION)
    words = len(normalized.split())
    if words == 0:
        warnings.append(OutputWarning.NO_TEXT)
    elif words < MIN_WORD_RATE * speech_seconds:
        warnings.append(OutputWarning.TOO_FEW_WORDS)
    elif words > MAX_WORD_RATE * speech_seconds:
        warnings.append(OutputWarning.TOO_MANY_WORDS)
    return warnings
