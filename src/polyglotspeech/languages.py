"""Supported languages and their per-language settings.

This module is the single source of truth for which languages the project supports.
Every other module looks languages up here instead of hard-coding codes or names.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Language(StrEnum):
    """Languages supported by PolyglotSpeech, identified by ISO 639-1 code."""

    POLISH = "pl"
    ENGLISH = "en"
    TURKISH = "tr"


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    """Static settings for one supported language.

    Attributes:
        language: The language this spec describes.
        display_name: Human-readable English name.
        fleurs_config: Configuration name of the language in the FLEURS dataset.
        whisper_language: Language name expected by Whisper's tokenizer.
    """

    language: Language
    display_name: str
    fleurs_config: str
    whisper_language: str


_SPECS: dict[Language, LanguageSpec] = {
    Language.POLISH: LanguageSpec(Language.POLISH, "Polish", "pl_pl", "polish"),
    Language.ENGLISH: LanguageSpec(Language.ENGLISH, "English", "en_us", "english"),
    Language.TURKISH: LanguageSpec(Language.TURKISH, "Turkish", "tr_tr", "turkish"),
}


def get_spec(language: Language) -> LanguageSpec:
    """Return the settings for a supported language."""
    return _SPECS[language]


def parse_language(code: str) -> Language:
    """Parse an ISO 639-1 code such as ``"pl"`` into a :class:`Language`.

    Raises:
        ValueError: If the code is not a supported language.
    """
    normalized = code.strip().lower()
    try:
        return Language(normalized)
    except ValueError:
        supported = ", ".join(lang.value for lang in Language)
        raise ValueError(
            f"Unsupported language code {code!r}; expected one of: {supported}"
        ) from None
