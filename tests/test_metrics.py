from __future__ import annotations

import jiwer
import pytest

from polyglotspeech.eval.metrics import ErrorCounts, char_errors, total, word_errors


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("a b c d", "a b c d", ErrorCounts(hits=4)),
        ("a b c d", "a x c d", ErrorCounts(hits=3, substitutions=1)),
        ("a b c d", "a c d", ErrorCounts(hits=3, deletions=1)),
        ("a b c d", "a b c d e", ErrorCounts(hits=4, insertions=1)),
        ("a b c d", "", ErrorCounts(deletions=4)),
        ("a b", "x y z", ErrorCounts(substitutions=2, insertions=1)),
    ],
)
def test_word_errors_hand_computed(reference: str, hypothesis: str, expected: ErrorCounts) -> None:
    assert word_errors(reference, hypothesis) == expected


def test_character_errors_count_spaces() -> None:
    counts = char_errors("ab cd", "abcd")
    assert counts == ErrorCounts(hits=4, deletions=1)
    assert counts.reference_length == 5


def test_error_rate() -> None:
    counts = ErrorCounts(hits=6, substitutions=1, deletions=1, insertions=2)
    assert counts.reference_length == 8
    assert counts.errors == 4
    assert counts.error_rate == pytest.approx(0.5)


def test_error_rate_can_exceed_one() -> None:
    assert word_errors("a", "x y z").error_rate == pytest.approx(3.0)


def test_error_rate_of_empty_reference_is_undefined() -> None:
    with pytest.raises(ValueError, match="undefined"):
        _ = ErrorCounts(insertions=2).error_rate


@pytest.mark.parametrize("reference", ["", "   "])
def test_empty_reference_is_rejected(reference: str) -> None:
    with pytest.raises(ValueError, match="empty after normalisation"):
        word_errors(reference, "a")
    with pytest.raises(ValueError, match="empty after normalisation"):
        char_errors(reference, "a")


def test_total_sums_counts() -> None:
    parts = [ErrorCounts(1, 2, 3, 4), ErrorCounts(10, 20, 30, 40)]
    assert total(parts) == ErrorCounts(11, 22, 33, 44)
    assert total([]) == ErrorCounts()


# References and hypotheses with very different lengths, so that a mean of per-utterance
# rates would differ from the corpus rate.
_REFERENCES = [
    "ala ma kota",
    "to jest bardzo długie zdanie o niczym szczególnym ale z wieloma słowami",
    "tak",
    "dzień dobry wszystkim",
]
_HYPOTHESES = [
    "ala ma kot",
    "to jest bardzo długie zdanie o niczym szczególnym ale wieloma słowami tu",
    "nie",
    "",
]


def test_corpus_rates_match_jiwer() -> None:
    words = total(word_errors(r, h) for r, h in zip(_REFERENCES, _HYPOTHESES, strict=True))
    chars = total(char_errors(r, h) for r, h in zip(_REFERENCES, _HYPOTHESES, strict=True))

    assert words.error_rate == pytest.approx(jiwer.wer(_REFERENCES, _HYPOTHESES))
    assert chars.error_rate == pytest.approx(jiwer.cer(_REFERENCES, _HYPOTHESES))


def test_corpus_rate_is_not_the_mean_of_utterance_rates() -> None:
    per_utterance = [word_errors(r, h) for r, h in zip(_REFERENCES, _HYPOTHESES, strict=True)]
    mean_of_rates = sum(c.error_rate for c in per_utterance) / len(per_utterance)
    assert total(per_utterance).error_rate != pytest.approx(mean_of_rates)
