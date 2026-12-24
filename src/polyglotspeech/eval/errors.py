"""Error analysis of stored evaluation runs: what kind of errors, and where.

Works on the normalised texts in ``utterances.jsonl``, so no model is needed. Everything here
is descriptive: it explains a WER difference, it does not test one (see
:mod:`polyglotspeech.eval.compare`). The categories are simple string rules, not a
morphological analysis; ``ending`` in particular only suggests an inflection error.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise, takewhile
from typing import Any

import jiwer
from rapidfuzz.distance import Levenshtein

from polyglotspeech.eval.compare import Run, check_comparable, group_error_rates

# Substitution categories; the first matching rule applies.
NUMBER = "number"  # a digit on either side, e.g. "15" / "pietnascie"
DIACRITICS = "diacritics"  # equal without diacritics, e.g. "zolw" with or without its marks
ENDING = "ending"  # same beginning, different ending, e.g. "domu" / "domem"
SIMILAR = "similar"  # at most a third of the letters differ, e.g. "argentyna" / "argentina"
OTHER = "other"
CATEGORIES_NOTE = (
    "Approximate: simple string rules, not a linguistic analysis. Use the counts to compare "
    "systems and to find examples, not as exact numbers of inflection or spelling errors."
)
SUBSTITUTION_CATEGORIES = (NUMBER, DIACRITICS, ENDING, SIMILAR, OTHER)

_MIN_COMMON_PREFIX = 3
_MAX_ENDING = 3
_MAX_SIMILAR_DISTANCE = 1 / 3
# Letters whose diacritic is part of the letter, so Unicode decomposition does not remove it:
# U+0142 (Polish l with stroke) and U+0131 (Turkish dotless i).
_UNDECOMPOSABLE = str.maketrans({"\u0142": "l", "\u0131": "i"})

# Signs of a decoding failure rather than of misheard words.
EMPTY = "empty"  # no output
TRUNCATED = "truncated"  # fewer than half of the reference words
OVERLONG = "overlong"  # over 1.5 times the reference words and at least 5 more
REPETITION = "repetition"  # a phrase 3 times in a row, unlike the reference, or a symbol loop
_MAX_PHRASE_WORDS = 5
_REPETITIONS = 3
# The same symbol 5 times in a row. Normalisation removes symbols, so only the raw output shows it.
_SYMBOL_LOOP = re.compile(r"([^\w\s])\1{4,}")


def strip_diacritics(word: str) -> str:
    """Remove diacritics from a lower-case word."""
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).translate(_UNDECOMPOSABLE)


def _has_digit(text: str) -> bool:
    return any(c.isdigit() for c in text)


def substitution_category(reference: str, hypothesis: str) -> str:
    """Classify one substituted word pair."""
    if _has_digit(reference) or _has_digit(hypothesis):
        return NUMBER
    if strip_diacritics(reference) == strip_diacritics(hypothesis):
        return DIACRITICS
    common = takewhile(lambda pair: pair[0] == pair[1], zip(reference, hypothesis, strict=False))
    prefix = len(list(common))
    longest_ending = max(len(reference), len(hypothesis)) - prefix
    if (
        prefix >= _MIN_COMMON_PREFIX
        and longest_ending <= _MAX_ENDING
        and reference[-1] != hypothesis[-1]  # otherwise the difference is inside the word
    ):
        return ENDING
    if Levenshtein.normalized_distance(reference, hypothesis) <= _MAX_SIMILAR_DISTANCE:
        return SIMILAR
    return OTHER


def _repeats_phrase(words: Sequence[str]) -> bool:
    for size in range(1, _MAX_PHRASE_WORDS + 1):
        for start in range(len(words) - size * _REPETITIONS + 1):
            phrase = words[start : start + size]
            if all(
                words[start + size * k : start + size * (k + 1)] == phrase
                for k in range(1, _REPETITIONS)
            ):
                return True
    return False


def repeats_itself(hypothesis: str, raw_hypothesis: str) -> bool:
    """Whether an output loops, from its normalised text and the raw output."""
    return _SYMBOL_LOOP.search(raw_hypothesis) is not None or _repeats_phrase(hypothesis.split())


def decoding_failures(reference: str, hypothesis: str, raw_hypothesis: str = "") -> list[str]:
    """Signs of a decoding failure in one utterance, from normalised texts and the raw output."""
    symbol_loop = _SYMBOL_LOOP.search(raw_hypothesis) is not None
    ref, hyp = reference.split(), hypothesis.split()
    if not hyp:
        return [EMPTY, REPETITION] if symbol_loop else [EMPTY]
    failures = []
    if len(hyp) < 0.5 * len(ref):
        failures.append(TRUNCATED)
    if len(hyp) > 1.5 * len(ref) and len(hyp) >= len(ref) + 5:
        failures.append(OVERLONG)
    if symbol_loop or (_repeats_phrase(hyp) and not _repeats_phrase(ref)):
        failures.append(REPETITION)
    return failures


def word_boundary_errors(reference: str, hypothesis: str) -> int:
    """Two reference words written as one in the hypothesis, or one written as two."""
    ref, hyp = reference.split(), hypothesis.split()

    def joined_pairs(words: list[str]) -> Counter[str]:
        return Counter(a + b for a, b in pairwise(words))

    def new_words(words: list[str], others: list[str]) -> Counter[str]:
        return Counter(words) - Counter(others)

    merged = joined_pairs(ref) & new_words(hyp, ref)
    split = joined_pairs(hyp) & new_words(ref, hyp)
    return merged.total() + split.total()


def substituted_pairs(reference: str, hypothesis: str) -> list[tuple[str, str]]:
    """Substituted (reference, hypothesis) word pairs of the minimum-edit alignment."""
    ref, hyp = reference.split(), hypothesis.split()
    pairs: list[tuple[str, str]] = []
    for chunk in jiwer.process_words(reference, hypothesis).alignments[0]:
        if chunk.type == "substitute":
            ours = ref[chunk.ref_start_idx : chunk.ref_end_idx]
            theirs = hyp[chunk.hyp_start_idx : chunk.hyp_end_idx]
            pairs += zip(ours, theirs, strict=True)
    return pairs


def leading_words_lost(reference: str, hypothesis: str) -> int:
    """How many words are missing before the first word that was recognised at all.

    Whisper can leave out the beginning of a recording and continue fluently, which no other
    check notices.
    """
    first = next(iter(jiwer.process_words(reference, hypothesis).alignments[0]), None)
    return first.ref_end_idx if first and first.type == "delete" else 0


def _pair_rows(pairs: Counter[tuple[str, str]], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"reference": ref, "hypothesis": hyp, "count": count}
        for (ref, hyp), count in ordered[:limit]
        if count > 1  # a pair seen once is not a pattern
    ]


def analyze(run: Run, top: int = 25) -> dict[str, Any]:
    """Error profile of one run."""
    categories: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    failures: dict[str, list[int]] = {k: [] for k in (EMPTY, TRUNCATED, OVERLONG, REPETITION)}
    boundary_errors = 0
    for utterance in run.utterances:
        reference = utterance["reference_normalized"]
        hypothesis = utterance["hypothesis_normalized"]
        for pair in substituted_pairs(reference, hypothesis):
            categories[substitution_category(*pair)] += 1
            pairs[pair] += 1
        boundary_errors += word_boundary_errors(reference, hypothesis)
        for failure in decoding_failures(reference, hypothesis, utterance["hypothesis"]):
            failures[failure].append(utterance["row_index"])

    words = run.summary["metrics"]["words"]
    length = words["reference_length"]
    return {
        "wer": run.summary["metrics"]["wer"],
        "cer": run.summary["metrics"]["cer"],
        "substitution_rate": words["substitutions"] / length,
        "deletion_rate": words["deletions"] / length,
        "insertion_rate": words["insertions"] / length,
        "substitution_categories": {name: categories[name] for name in SUBSTITUTION_CATEGORIES},
        "word_boundary_errors": boundary_errors,
        "decoding_failures": failures,  # row indices, to inspect them
        "frequent_substitutions": _pair_rows(pairs, top),
    }


def _duration_label(seconds: float) -> str:
    if seconds < 8:
        return "0-8 s"
    return "8-15 s" if seconds < 15 else "over 15 s"


def _word_error_count(utterance: dict[str, Any]) -> int:
    words = utterance["words"]
    return int(words["substitutions"] + words["deletions"] + words["insertions"])


def _changes(baseline: Run, candidate: Run, top: int) -> dict[str, Any]:
    """Utterances that got better or worse, with the largest changes."""
    rows = []
    for ours, theirs in zip(baseline.utterances, candidate.utterances, strict=True):
        before, after = _word_error_count(ours), _word_error_count(theirs)
        rows.append(
            {
                "row_index": ours["row_index"],
                "baseline_errors": before,
                "candidate_errors": after,
                "reference": ours["reference_normalized"],
                "baseline": ours["hypothesis_normalized"],
                "candidate": theirs["hypothesis_normalized"],
            }
        )

    def change(row: dict[str, Any]) -> int:
        return int(row["candidate_errors"] - row["baseline_errors"])

    better = sorted((r for r in rows if change(r) < 0), key=lambda r: (change(r), r["row_index"]))
    worse = sorted((r for r in rows if change(r) > 0), key=lambda r: (-change(r), r["row_index"]))
    return {
        "utterances_better": len(better),
        "utterances_worse": len(worse),
        "utterances_unchanged": len(rows) - len(better) - len(worse),
        "largest_improvements": better[:top],
        "largest_regressions": worse[:top],
    }


def compare_errors(baseline: Run, candidate: Run, top: int = 10) -> dict[str, Any]:
    """Error profiles of two comparable runs, WER per group, and what changed."""
    check_comparable(baseline, candidate)
    utterances = baseline.utterances
    groups = {
        "duration": [_duration_label(u["duration_seconds"]) for u in utterances],
        "numbers": [
            "with digits" if _has_digit(u["reference_normalized"]) else "without digits"
            for u in utterances
        ],
    }
    if any(u.get("speaker_id") for u in utterances):
        groups["speaker"] = [str(u.get("speaker_id")) for u in utterances]
    return {
        "note": CATEGORIES_NOTE,
        "baseline": analyze(baseline),
        "candidate": analyze(candidate),
        "groups": {
            name: group_error_rates(baseline, candidate, labels) for name, labels in groups.items()
        },
        "changes": _changes(baseline, candidate, top),
    }
