from __future__ import annotations

import pytest

from polyglotspeech.languages import Language
from polyglotspeech.text import NORMALIZER_VERSION, normalize

PL, EN, TR = Language.POLISH, Language.ENGLISH, Language.TURKISH


def test_version_is_recorded() -> None:
    assert NORMALIZER_VERSION == "1"


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # Turkish casing: dotted and dotless I are different letters.
        ("İstanbul", TR, "istanbul"),
        ("IRMAK", TR, "ırmak"),
        ("Iğdır'ın İLÇELERİ", TR, "ığdırın ilçeleri"),
        # Other languages use standard casing.
        ("Istanbul", EN, "istanbul"),
        ("INNE", PL, "inne"),
    ],
)
def test_language_aware_lowercasing(text: str, language: Language, expected: str) -> None:
    assert normalize(text, language) == expected


def test_turkish_capital_dotted_i_does_not_leave_a_combining_dot() -> None:
    # Regression guard: str.lower() turns "İ" into "i" + U+0307 COMBINING DOT ABOVE.
    assert "\u0307" not in normalize("İzmir", TR)
    assert "\u0307" in "İzmir".lower()  # documents the pitfall being avoided


def test_polish_diacritics_are_preserved() -> None:
    assert normalize("Źródło: Łódź, Śląsk i żółć.", PL) == "źródło łódź śląsk i żółć"


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Japonya'yı", TR, "japonyayı"),
        ("Japonya’yı", TR, "japonyayı"),
        ("doesn't", EN, "doesnt"),
        ("Martelly'ego", PL, "martellyego"),
    ],
)
def test_apostrophes_are_removed(text: str, language: Language, expected: str) -> None:
    assert normalize(text, language) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Wi-Fi", "wi fi"),
        ("full-iron rails", "full iron rails"),
        ("1990–2000", "1990 2000"),
        ("so — finally", "so finally"),
    ],
)
def test_hyphens_and_dashes_split_words(text: str, expected: str) -> None:
    assert normalize(text, EN) == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("7.000 adaya", TR, "7000 adaya"),
        ("1,400 people", EN, "1400 people"),
        ("o 8% więcej", PL, "o 8 więcej"),
        ("w 2010 roku.", PL, "w 2010 roku"),
        ("end. 5 more", EN, "end 5 more"),
    ],
)
def test_digit_group_separators_are_removed(text: str, language: Language, expected: str) -> None:
    assert normalize(text, language) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("„Tak” – powiedział (cicho)…", "tak powiedział cicho"),
        ('He said: "Yes!"', "he said yes"),
        ("a/b; c", "a b c"),
    ],
)
def test_punctuation_and_symbols_become_spaces(text: str, expected: str) -> None:
    assert normalize(text, PL) == expected


@pytest.mark.parametrize("text", ["", "   ", "...", "„ ”", "\t\n"])
def test_text_without_words_normalises_to_empty(text: str) -> None:
    assert normalize(text, EN) == ""


def test_compatibility_forms_are_unified() -> None:
    # NFKC: full-width letters and the "ﬁ" ligature become plain letters.
    assert normalize("ＡＢＣ ﬁle", EN) == "abc file"


def test_combining_and_precomposed_forms_match() -> None:
    decomposed = "z\u0307o\u0301\u0142w"  # ż ó ł written with combining marks where possible
    assert normalize(decomposed, PL) == normalize("żółw", PL)


def test_normalisation_is_idempotent() -> None:
    once = normalize("„İstanbul’un” 7.000 Wi-Fi noktası…", TR)
    assert normalize(once, TR) == once
