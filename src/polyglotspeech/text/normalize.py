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
4. Numbers follow the language's own conventions (see ``_NUMBER_FORMATS``):

   * a thousands separator inside a well-formed group (1-3 leading digits, then groups of
     exactly three) is removed, so Turkish ``19.500``, English ``19,500`` and Polish
     ``19 500`` all become ``19500``;
   * the decimal separator between digits is kept, so ``3,5`` (Polish, Turkish) and ``3.5``
     (English) stay distinct from ``35``.

   A separator that is neither, such as ``3.5`` in Turkish, splits the number like any other
   punctuation. A space between two numbers can be read as a thousands separator in Polish
   (``15 300``); this rare ambiguity is accepted.
5. Every other punctuation or symbol character becomes a space (hyphens split words).
6. Whitespace is collapsed.

Numbers are not spelled out; digits and number words remain different tokens. The output
is idempotent: normalising it again leaves it unchanged.

Any change to these rules must bump ``NORMALIZER_VERSION``: stored results record it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from polyglotspeech.languages import Language

NORMALIZER_VERSION = "2"

# Non-ASCII characters are written as escapes so that look-alike characters are explicit.
# Apostrophe variants: ' U+2019 U+2018 U+02BC ` U+00B4
_APOSTROPHES = re.compile("['\u2019\u2018\u02bc`\u00b4]")
_DECIMAL_MARK = "\ue000"  # private-use placeholder: survives the punctuation step
_WHITESPACE = re.compile(r"\s+")
# Turkish: I -> U+0131 LATIN SMALL LETTER DOTLESS I, U+0130 LATIN CAPITAL LETTER I WITH DOT -> i
_TURKISH_CAPITAL_I = str.maketrans({"I": "\u0131", "\u0130": "i"})


def _lower(text: str, language: Language) -> str:
    if language is Language.TURKISH:
        text = text.translate(_TURKISH_CAPITAL_I)
    return text.lower()


@dataclass(frozen=True, slots=True)
class _NumberFormat:
    thousands_group: re.Pattern[str]
    thousands_separators: str
    decimal: re.Pattern[str]
    decimal_separator: str


def _number_format(thousands_separators: str, decimal_separator: str) -> _NumberFormat:
    separators = (
        re.escape(thousands_separators)
        if len(thousands_separators) == 1
        else ("[" + re.escape(thousands_separators) + "]")
    )
    return _NumberFormat(
        thousands_group=re.compile(rf"(?<!\d)\d{{1,3}}(?:{separators}\d{{3}})+(?!\d)"),
        thousands_separators=thousands_separators,
        decimal=re.compile(rf"(?<=\d){re.escape(decimal_separator)}(?=\d)"),
        decimal_separator=decimal_separator,
    )


# After NFKC, no-break spaces (U+00A0, U+202F) are plain spaces. Polish writes thousands
# with a space (FLEURS: "19 500"); a dot is also accepted because it is never a Polish
# decimal mark.
_NUMBER_FORMATS = {
    Language.ENGLISH: _number_format(",", "."),
    Language.POLISH: _number_format(" .", ","),
    Language.TURKISH: _number_format(".", ","),
}


def _normalize_numbers(text: str, language: Language) -> str:
    number_format = _NUMBER_FORMATS[language]

    def drop_separators(match: re.Match[str]) -> str:
        group = match.group()
        for separator in number_format.thousands_separators:
            group = group.replace(separator, "")
        return group

    text = number_format.thousands_group.sub(drop_separators, text)
    return number_format.decimal.sub(_DECIMAL_MARK, text)


def _is_punctuation_or_symbol(character: str) -> bool:
    return unicodedata.category(character)[0] in {"P", "S"}


def normalize(text: str, language: Language) -> str:
    """Normalise a transcript for word and character error rate computation."""
    text = unicodedata.normalize("NFKC", text)
    text = _lower(text, language)
    text = _APOSTROPHES.sub("", text)
    text = _normalize_numbers(text, language)
    text = "".join(" " if _is_punctuation_or_symbol(c) else c for c in text)
    text = text.replace(_DECIMAL_MARK, _NUMBER_FORMATS[language].decimal_separator)
    return _WHITESPACE.sub(" ", text).strip()
