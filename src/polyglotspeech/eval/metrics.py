"""Word and character error counts, computed with jiwer.

Counts are kept per utterance so that corpus totals, confidence intervals and error
analyses can all be derived from the same numbers. Corpus error rates are always
``total errors / total reference length``, never a mean of per-utterance rates, which
would over-weight short utterances.

Inputs must already be normalised (see :mod:`polyglotspeech.text`). Character counts
include spaces, as in jiwer's CER.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import jiwer


@dataclass(frozen=True, slots=True)
class ErrorCounts:
    """Alignment counts between one reference and one hypothesis (or a sum of them)."""

    hits: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def reference_length(self) -> int:
        """Number of reference units (words or characters)."""
        return self.hits + self.substitutions + self.deletions

    @property
    def errors(self) -> int:
        """Total edit operations: substitutions + deletions + insertions."""
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        """Errors divided by reference length (WER for words, CER for characters).

        Raises:
            ValueError: If the reference is empty, where the rate is undefined.
        """
        if self.reference_length == 0:
            raise ValueError("Error rate is undefined for an empty reference")
        return self.errors / self.reference_length

    def __add__(self, other: ErrorCounts) -> ErrorCounts:
        return ErrorCounts(
            hits=self.hits + other.hits,
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
        )


def _require_reference(reference: str) -> None:
    if not reference.strip():
        raise ValueError("Reference is empty after normalisation")


def word_errors(reference: str, hypothesis: str) -> ErrorCounts:
    """Align two normalised transcripts word by word."""
    _require_reference(reference)
    output = jiwer.process_words(reference, hypothesis)
    return ErrorCounts(output.hits, output.substitutions, output.deletions, output.insertions)


def char_errors(reference: str, hypothesis: str) -> ErrorCounts:
    """Align two normalised transcripts character by character (spaces included)."""
    _require_reference(reference)
    output = jiwer.process_characters(reference, hypothesis)
    return ErrorCounts(output.hits, output.substitutions, output.deletions, output.insertions)


def total(counts: Iterable[ErrorCounts]) -> ErrorCounts:
    """Sum per-utterance counts into corpus counts."""
    result = ErrorCounts()
    for item in counts:
        result += item
    return result
