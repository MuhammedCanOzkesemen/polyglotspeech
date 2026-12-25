"""Signs that a transcript is wrong, found without knowing what was said.

These checks never change or remove text: a short "Evet." or a real "no, no, no" must survive.
The checks cannot notice a plausible wrong sentence.
"""

from __future__ import annotations

import unicodedata
from enum import StrEnum

from polyglotspeech.eval.errors import repeats_itself
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

# Words per second of detected speech, fixed in docs/hallucination-plan.md.
MIN_WORD_RATE = 0.5
MAX_WORD_RATE = 5.0
MIN_FOREIGN_LETTERS = 2


class OutputWarning(StrEnum):
    """Why a transcript should be read with care."""

    NO_TEXT = "no_text"  # speech was detected, but the model wrote nothing
    REPETITION = "repetition"
    TOO_FEW_WORDS = "too_few_words"  # speech may be missing
    TOO_MANY_WORDS = "too_many_words"  # text may be invented
    OTHER_ALPHABET = "other_alphabet"  # the wrong language may be selected
    SHORT_SPEECH = "short_speech"  # one word can be a noise, or the opposite of what was said
    # A short sound that is probably no speech, or whose second transcription was different.
    UNCONFIRMED = "unconfirmed"
    SECOND_ATTEMPT = "second_attempt"  # the first one wrote nothing for this recording


def _uses_another_alphabet(text: str) -> bool:
    """Whether a text has letters that none of our languages uses.

    A single one can be a symbol, such as a Greek letter in a formula.
    """
    letters = (c for c in text if unicodedata.category(c) in {"Lu", "Ll", "Lt", "Lo"})
    foreign = sum(not unicodedata.name(c, "").startswith("LATIN") for c in letters)
    return foreign >= MIN_FOREIGN_LETTERS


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
    if _uses_another_alphabet(text):
        warnings.append(OutputWarning.OTHER_ALPHABET)
    return warnings
