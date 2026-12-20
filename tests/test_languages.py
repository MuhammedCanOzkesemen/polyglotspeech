from __future__ import annotations

import pytest

from polyglotspeech.languages import Language, get_spec, parse_language


def test_every_language_has_a_spec() -> None:
    for language in Language:
        assert get_spec(language).language is language


@pytest.mark.parametrize(
    ("language", "fleurs_config", "whisper_language"),
    [
        (Language.POLISH, "pl_pl", "polish"),
        (Language.ENGLISH, "en_us", "english"),
        (Language.TURKISH, "tr_tr", "turkish"),
    ],
)
def test_spec_values(language: Language, fleurs_config: str, whisper_language: str) -> None:
    spec = get_spec(language)
    assert spec.fleurs_config == fleurs_config
    assert spec.whisper_language == whisper_language


@pytest.mark.parametrize("code", ["pl", "PL", " pl "])
def test_parse_language_accepts_case_and_whitespace(code: str) -> None:
    assert parse_language(code) is Language.POLISH


@pytest.mark.parametrize("code", ["de", "", "polish", "pl_pl"])
def test_parse_language_rejects_unsupported_codes(code: str) -> None:
    with pytest.raises(ValueError, match="Unsupported language code"):
        parse_language(code)
