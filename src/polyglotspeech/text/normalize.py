"""Language-aware text normalisation for ASR evaluation.

References and hypotheses are always passed through the *same* normaliser before WER/CER
is computed, so baseline and fine-tuned models are scored identically. The rules were
chosen by inspecting the FLEURS validation split only; the test split was not used.

Rules, in order:

1. Unicode NFKC (compatibility forms, combining marks composed).
2. Language-aware lower-casing. Turkish maps ``I`` to U+0131 (dotless i) and U+0130
   (capital dotted I) to ``i``; Python's ``str.lower`` would map U+0130 to ``i`` + U+0307
   and ``I`` to ``i``.
3. Apostrophes are removed, so "Japonya'da" and "Japonyada" match.
4. ``.`` and ``,`` between digits are removed, so ``7.000`` and ``7000`` match.
5. Every other punctuation or symbol character becomes a space (hyphens split words).
6. Whitespace is collapsed.

Numbers are not spelled out; digits and number words remain different tokens.

Any change to these rules must bump ``NORMALIZER_VERSION``: stored results record it.
"""

from __future__ import annotations

import re
import unicodedata

from polyglotspeech.languages import Language

NORMALIZER_VERSION = "1"

# Non-ASCII characters are written as escapes so that look-alike characters are explicit.
# Apostrophe variants: ' U+2019 U+2018 U+02BC ` U+00B4
_APOSTROPHES = re.compile("['\u2019\u2018\u02bc`\u00b4]")
_DIGIT_GROUP_SEPARATOR = re.compile(r"(?<=\d)[.,](?=\d)")
_WHITESPACE = re.compile(r"\s+")
# Turkish: I -> U+0131 LATIN SMALL LETTER DOTLESS I, U+0130 LATIN CAPITAL LETTER I WITH DOT -> i
_TURKISH_CAPITAL_I = str.maketrans({"I": "\u0131", "\u0130": "i"})


def _lower(text: str, language: Language) -> str:
    if language is Language.TURKISH:
        text = text.translate(_TURKISH_CAPITAL_I)
    return text.lower()


def _is_punctuation_or_symbol(character: str) -> bool:
    return unicodedata.category(character)[0] in {"P", "S"}


def normalize(text: str, language: Language) -> str:
    """Normalise a transcript for word and character error rate computation."""
    text = unicodedata.normalize("NFKC", text)
    text = _lower(text, language)
    text = _APOSTROPHES.sub("", text)
    text = _DIGIT_GROUP_SEPARATOR.sub("", text)
    text = "".join(" " if _is_punctuation_or_symbol(c) else c for c in text)
    return _WHITESPACE.sub(" ", text).strip()
