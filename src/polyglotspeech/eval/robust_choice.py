"""Compare two systems in difficult conditions: the rule of docs/robustness-plan.md, section 10.

It was fixed before the measurement. "No difference demonstrated" is not "equal", so a comparison
passes only if the data rule out a relevant loss. The rule proposes; people decide.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from polyglotspeech.data.conversations import SHORT_SECONDS
from polyglotspeech.eval.compare import (
    MIN_CLUSTERS,
    REPLICATES,
    SEED,
    ComparisonError,
    Interval,
    Run,
    bootstrap_interval,
    check_comparable,
    cluster_totals,
    resample,
)
from polyglotspeech.eval.errors import leading_words_lost, repeats_itself

BETTER = "better"
LOSS_RULED_OUT = "loss ruled out"
LOSS_SHOWN = "loss shown"
NOT_DECIDED = "not decided"
PASSED = (BETTER, LOSS_RULED_OUT)

# What a confidence is worth, decided in polyglotspeech.eval.flags.
USEFUL = "useful"
NOT_USEFUL = "not useful"
MIN_SETS = 2  # that must agree

MAX_LOSS_DIFFICULT = 0.02
MAX_LOSS_CLEAN = 0.005
MAX_MORE_LOOPS = 0.005  # share of utterances
STRICT_CONFIDENCE = 0.99  # several comparisons are made, so an advantage needs more evidence
MIN_WORDS_LOST = 3
MIN_GROUP_WORDS = 100

DEFAULT = "default"
CHALLENGER = "challenger"
OPEN = "open"

# The two systems of section 10. Both have Bitig in CTranslate2 for Turkish.
SYSTEM_A = "A"  # Cohere in transcribe.cpp: fast, without a confidence
SYSTEM_B = "B"  # Cohere in transformers: slower, with a confidence

Utterance = Mapping[str, Any]
Pair = tuple[Utterance, Utterance]


@dataclass(frozen=True, slots=True)
class Difference:
    """WER of the candidate minus WER of the baseline."""

    estimate: float
    interval_95: tuple[float, float]
    interval_99: tuple[float, float]


def verdict(difference: Difference, max_loss: float) -> str:
    """One of the four results of section 5."""
    low, high = difference.interval_95
    if difference.interval_99[1] < 0:
        return BETTER
    if high < max_loss:
        return LOSS_RULED_OUT
    if low > 0:
        return LOSS_SHOWN
    return NOT_DECIDED


def word_errors(utterance: Utterance, capped: bool) -> int:
    """Wrong words; capped, an utterance counts at most as many as it has reference words.

    Without the cap a single endless loop can hide every other difference.
    """
    counts = utterance["words"]
    errors = int(counts["substitutions"] + counts["deletions"] + counts["insertions"])
    return min(errors, int(counts["reference_length"])) if capped else errors


def _loops(utterance: Utterance) -> bool:
    return repeats_itself(
        utterance["hypothesis_normalized"], utterance["hypothesis"]
    ) and not repeats_itself(utterance["reference_normalized"], "")


def _has_digits(pair: Pair) -> bool:
    texts = [pair[0]["reference_normalized"], *(u["hypothesis_normalized"] for u in pair)]
    return any(character.isdigit() for text in texts for character in text)


def _difference(pairs: Sequence[Pair], capped: bool) -> Difference:
    table = [
        (*(word_errors(u, capped) for u in pair), int(pair[0]["words"]["reference_length"]))
        for pair in pairs
    ]
    totals, strata = cluster_totals([pair[0] for pair in pairs], table)
    if len(totals) < MIN_CLUSTERS:
        raise ComparisonError(f"Only {len(totals)} independent groups, too few for an interval")
    draws = resample(totals, strata, REPLICATES, np.random.default_rng(SEED)).astype(np.float64)
    differences = (draws[:, 1] - draws[:, 0]) / draws[:, 2]
    base, candidate, words = (int(value) for value in totals.sum(axis=0))
    estimate = (candidate - base) / words

    def bounds(interval: Interval) -> tuple[float, float]:
        return interval.low, interval.high

    return Difference(
        estimate,
        bounds(bootstrap_interval(estimate, differences)),
        bounds(bootstrap_interval(estimate, differences, STRICT_CONFIDENCE)),
    )


def _rates(utterances: Iterable[Utterance]) -> dict[str, Any]:
    """Descriptive numbers of one system."""
    rows = list(utterances)
    words = sum(int(u["words"]["reference_length"]) for u in rows)
    if not words:
        return {"utterances": 0}
    lost = [leading_words_lost(u["reference_normalized"], u["hypothesis_normalized"]) for u in rows]
    return {
        "utterances": len(rows),
        "reference_words": words,
        "wer": sum(word_errors(u, capped=False) for u in rows) / words,
        "capped_wer": sum(word_errors(u, capped=True) for u in rows) / words,
        **{
            f"{kind}_rate": sum(int(u["words"][kind]) for u in rows) / words
            for kind in ("substitutions", "deletions", "insertions")
        },
        "empty": sum(not u["hypothesis_normalized"] for u in rows),
        "loops": sum(_loops(u) for u in rows),
        "beginnings_lost": sum(count >= MIN_WORDS_LOST for count in lost),
    }


def _by_group(pairs: Sequence[Pair]) -> dict[str, Any]:
    """Capped WER of both systems per group with enough words, the worst group first."""
    groups: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        if pair[0].get("group"):
            groups[pair[0]["group"]].append(pair)
    table = {
        name: (_rates(ours for ours, _ in group), _rates(theirs for _, theirs in group))
        for name, group in groups.items()
    }
    return {
        name: {
            "reference_words": ours["reference_words"],
            "baseline": ours["capped_wer"],
            "candidate": theirs["capped_wer"],
        }
        for name, (ours, theirs) in sorted(
            table.items(), key=lambda item: -max(side["capped_wer"] for side in item[1])
        )
        if ours["reference_words"] >= MIN_GROUP_WORDS
    }


def judge(
    runs: Mapping[str, tuple[Run, Run]], max_loss: float, capped: bool = True
) -> dict[str, Any]:
    """Compare a candidate with a baseline over one or several versions of the same data.

    Args:
        runs: Baseline and candidate by version. All versions are pooled, and an utterance stays
            together with its other versions in the bootstrap.
        max_loss: The loss that the data must rule out.
        capped: Whether the decision uses the capped WER.

    Raises:
        ComparisonError: If runs do not belong together or are too small.
    """
    pooled: list[Pair] = []
    short: list[Pair] = []
    versions = {}
    for name, (baseline, candidate) in runs.items():
        check_comparable(baseline, candidate)
        pairs = list(zip(baseline.utterances, candidate.utterances, strict=True))
        long_enough = [pair for pair in pairs if pair[0]["duration_seconds"] >= SHORT_SECONDS]
        pooled += long_enough
        short += [pair for pair in pairs if pair[0]["duration_seconds"] < SHORT_SECONDS]
        versions[name] = {
            "baseline": _rates(ours for ours, _ in long_enough),
            "candidate": _rates(theirs for _, theirs in long_enough),
        }
    difference = _difference(pooled, capped)
    result = verdict(difference, max_loss)

    # References that spell out numbers punish a model for writing digits.
    without = [pair for pair in pooled if not _has_digits(pair)]
    without_digits = _difference(without, capped)
    other = verdict(without_digits, max_loss)
    if result != other:
        result = LOSS_RULED_OUT if {result, other} <= set(PASSED) else NOT_DECIDED

    sides = {
        "baseline": _rates(ours for ours, _ in pooled),
        "candidate": _rates(theirs for _, theirs in pooled),
    }
    more_loops = (sides["candidate"]["loops"] - sides["baseline"]["loops"]) / len(pooled)
    if more_loops > MAX_MORE_LOOPS and result in PASSED:
        result = LOSS_SHOWN
    return {
        "verdict": result,
        "max_loss": max_loss,
        "decided_on": "capped WER" if capped else "WER",
        "difference": asdict(difference),
        "difference_without_digits": asdict(without_digits),
        "utterances_with_digits": len(pooled) - len(without),
        "more_loops": more_loops,
        **sides,
        "versions": versions,
        "groups": _by_group(pooled),
        "under_one_second": {
            "baseline": _rates(ours for ours, _ in short),
            "candidate": _rates(theirs for _, theirs in short),
        },
    }


def propose_model(verdicts: Mapping[str, str]) -> str:
    """Whether a challenger replaces the default, from its verdict in every main comparison."""
    if BETTER not in verdicts.values():
        return DEFAULT
    return CHALLENGER if all(value in PASSED for value in verdicts.values()) else OPEN


def propose_detection(passed: Mapping[str, bool], gate_against_leveled: str) -> str:
    """Which voice detection a model gets (docs/voice-detection.md, section 4).

    Args:
        passed: Whether every mode keeps the accuracy and stays within the limit for text
            without speech. "none" is the model without voice detection.
        gate_against_leveled: What `propose_model` says about the gate as a challenger.
    """
    if passed["leveled"] and passed["gate"]:
        return "gate" if gate_against_leveled == CHALLENGER else "leveled"
    return next((mode for mode in ("leveled", "gate", "none") if passed[mode]), NOT_DECIDED)


def propose_system(
    passed: Mapping[str, bool], confidences: Sequence[str], language_check: bool
) -> str | None:
    """Choose between a fast system without a confidence and a slower one with it.

    Args:
        passed: Whether system A and system B meet the limits for accuracy and time.
        confidences: What the confidence of Cohere is worth on every set (eval/flags.py).
        language_check: Whether language detection notices a wrongly selected language.
    """
    if not (passed[SYSTEM_A] and passed[SYSTEM_B]):
        return next((name for name in (SYSTEM_A, SYSTEM_B) if passed[name]), None)
    if confidences.count(USEFUL) >= MIN_SETS:
        return SYSTEM_B
    if len(confidences) - confidences.count(NOT_DECIDED) >= MIN_SETS or language_check:
        return SYSTEM_A
    return SYSTEM_B
