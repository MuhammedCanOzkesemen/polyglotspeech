from __future__ import annotations

import pytest

from polyglotspeech.languages import Language
from polyglotspeech.text import NORMALIZER_VERSION, normalize

PL, EN, TR = Language.POLISH, Language.ENGLISH, Language.TURKISH


def test_version_is_recorded() -> None:
    assert NORMALIZER_VERSION == "2"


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
        # Thousands separators of each language, as written in FLEURS validation.
        ("19 500 osób", PL, "19500 osób"),
        ("19\u00a0500 osób", PL, "19500 osób"),  # no-break space
        ("19.500 kişi", PL, "19500 kişi"),
        ("19,500 people", EN, "19500 people"),
        ("400,000", EN, "400000"),
        ("1,000,000", EN, "1000000"),
        ("19.500 kişi", TR, "19500 kişi"),
        ("7.000 adaya", TR, "7000 adaya"),
        # Thousands and decimal separators together.
        ("1,000.5", EN, "1000.5"),
        ("1.400,5", TR, "1400,5"),
        ("19 500,25", PL, "19500,25"),
        # Not well-formed groups: left as separate numbers.
        ("w latach 2010 200 osób", PL, "w latach 2010 200 osób"),
        ("1,00", EN, "1 00"),
        ("12.05.2010", PL, "12 05 2010"),
        # Unrelated digits and punctuation.
        ("o 8% więcej", PL, "o 8 więcej"),
        ("w 2010 roku.", PL, "w 2010 roku"),
        ("end. 5 more", EN, "end 5 more"),
        ("adasının 7. büyüğü", TR, "adasının 7 büyüğü"),
    ],
)
def test_thousands_separators_follow_the_language(
    text: str, language: Language, expected: str
) -> None:
    assert normalize(text, language) == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("3,5", PL, "3,5"),
        ("3,5", TR, "3,5"),
        ("3.5", EN, "3.5"),
        ("0,25 sekundy.", PL, "0,25 sekundy"),
        ("costs 2.75.", EN, "costs 2.75"),
        # A separator that is not the language's decimal mark splits the number.
        ("3.5", PL, "3 5"),
        ("3.5", TR, "3 5"),
        ("3,5", EN, "3 5"),
    ],
)
def test_decimal_separator_follows_the_language(
    text: str, language: Language, expected: str
) -> None:
    assert normalize(text, language) == expected


@pytest.mark.parametrize("language", [PL, EN, TR])
def test_decimals_are_not_confused_with_integers(language: Language) -> None:
    # Regression: version 1 normalised "3,5" and "3.5" to "35".
    integer = normalize("35", language)
    assert normalize("3,5", language) != integer
    assert normalize("3.5", language) != integer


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


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("„İstanbul’un” 7.000 Wi-Fi noktası… 3,5 km", TR),
        ("„Tak” – 19 500 osób, 3,5 km, 3.5 i 12.05.2010", PL),
        ("It's 1,000.5 km — or 3.5, 3,5!", EN),
    ],
)
def test_normalisation_is_idempotent(text: str, language: Language) -> None:
    once = normalize(text, language)
    assert normalize(once, language) == once
