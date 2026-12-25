"""Choosing a base model: one rule for every candidate, fixed before the measurement.

The rule never sees a model's name, size or reputation, only measurements, so exchanging two
names exchanges the result. It proposes; people decide. See docs/model-comparison-plan.md.

1. Accuracy. A model beats another one if it is demonstrably better in Polish on some set and
   demonstrably worse on none, unless it loses more in English or Turkish than it gains on
   clean Polish speech. Without a demonstrated difference in Polish, the other languages decide.
2. Cost. Between models that do not beat each other, the cheaper one is proposed only if the
   data also rule out a relevant loss. "Not demonstrated" does not mean "equal".
3. Otherwise the choice stays open and is made on the full table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from polyglotspeech.eval.compare import INCONCLUSIVE

CLEAN_POLISH = ("pl-fleurs", "pl-mls")
POLISH = (*CLEAN_POLISH, "pl-babble")
OTHER_LANGUAGES = ("en-fleurs", "tr-fleurs")
# Step 2: the largest WER loss that the interval may still contain: 1 point on clean speech and
# 2 points with babble. This judges which loss is acceptable, not how precise the data are, so
# near-equal models will often stay open.
MAX_POSSIBLE_LOSS = {
    "pl-fleurs": 0.01,
    "pl-mls": 0.01,
    "pl-babble": 0.02,
    "en-fleurs": 0.01,
    "tr-fleurs": 0.01,
}
# Latency and memory within 10% count as the same.
COST_MARGIN = 0.1

ACCURACY = "accuracy"
COST = "cost"
OPEN = "open"


@dataclass(frozen=True, slots=True)
class Gain:
    """How much lower the WER of one model is than that of another, with its interval."""

    estimate: float
    low: float
    high: float
    demonstrated: bool

    @classmethod
    def from_report(cls, report: Mapping[str, Any]) -> Gain:
        """Gain of the candidate in a report of ``polyglotspeech compare``.

        A conclusion that changes with the block length (MLS) does not count as demonstrated.
        """
        change = report["wer"]["difference"]
        robust = report["conclusion_robust_to_block_length"] is not False
        return cls(
            estimate=-change["estimate"],
            low=-change["high"],
            high=-change["low"],
            demonstrated=report["wer"]["conclusion"] != INCONCLUSIVE and robust,
        )

    def reversed(self) -> Gain:
        """The same comparison seen from the other model."""
        return Gain(-self.estimate, -self.high, -self.low, self.demonstrated)


@dataclass(frozen=True, slots=True)
class Cost:
    """What one user needs: median latency of one utterance, and peak GPU memory.

    A system of several models needs the memory measured with all of them loaded
    (``polyglotspeech memory``), not the sum or the largest of their own peaks.
    """

    latency_seconds: float
    memory_gb: float


@dataclass(frozen=True, slots=True)
class Proposal:
    """The outcome: ``remaining`` holds one model unless the reason is :data:`OPEN`."""

    remaining: tuple[str, ...]
    reason: str


# Two systems that use the same model for a language do not differ in it.
SAME_MODEL = Gain(0.0, 0.0, 0.0, demonstrated=False)

Gains = Mapping[str, Gain]  # by measurement, for one ordered pair of models


def beats(gains: Gains) -> bool:
    """Step 1 for one model against another, given its gains over the other one."""

    def demonstrated(names: tuple[str, ...]) -> tuple[list[float], list[float]]:
        values = [gains[name].estimate for name in names if gains[name].demonstrated]
        return [v for v in values if v > 0], [-v for v in values if v < 0]

    polish_gains, polish_losses = demonstrated(POLISH)
    other_gains, other_losses = demonstrated(OTHER_LANGUAGES)
    if polish_losses:
        return False
    if polish_gains:
        # A gain in points means more on clean speech, so babble cannot pay for another language.
        clean_gains, _ = demonstrated(CLEAN_POLISH)
        return max(other_losses, default=0.0) <= max(clean_gains, default=0.0)
    return bool(other_gains) and not other_losses


def is_cheaper(ours: Cost, theirs: Cost) -> bool:
    """Lower latency or memory, and neither of them higher."""
    ratios = (
        ours.latency_seconds / theirs.latency_seconds,
        ours.memory_gb / theirs.memory_gb,
    )
    return max(ratios) <= 1 + COST_MARGIN and min(ratios) < 1 - COST_MARGIN


def propose(gains: Mapping[tuple[str, str], Gains], costs: Mapping[str, Cost]) -> Proposal:
    """Apply the rule.

    Args:
        gains: For each pair of models (in either order), the gains of the first over the second.
        costs: Cost of every candidate.
    """
    table = dict(gains)
    for (ours, theirs), values in gains.items():
        table[theirs, ours] = {name: gain.reversed() for name, gain in values.items()}
    models = tuple(costs)
    for ours in models:
        for theirs in models:
            if ours != theirs and set(table.get((ours, theirs), {})) != set(MAX_POSSIBLE_LOSS):
                raise ValueError(f"Incomplete measurements for {ours} and {theirs}")

    remaining = tuple(
        m for m in models if not any(beats(table[other, m]) for other in models if other != m)
    )
    if len(remaining) == 1:
        return Proposal(remaining, ACCURACY)
    remaining = remaining or models  # every model is beaten by another one

    def without_relevant_loss(ours: str, theirs: str) -> bool:
        gains = table[ours, theirs]
        return all(gains[name].low >= -limit for name, limit in MAX_POSSIBLE_LOSS.items())

    for model in remaining:
        rivals = [other for other in remaining if other != model]
        if all(
            is_cheaper(costs[model], costs[rival]) and without_relevant_loss(model, rival)
            for rival in rivals
        ):
            return Proposal((model,), COST)
    return Proposal(remaining, OPEN)


def replaces_turkish_default(fleurs: Gain, mediaspeech: Gain) -> bool:
    """Whether a challenger takes over Turkish, given its gains over the default model.

    MediaSpeech decides. FLEURS can only speak against a challenger, because Bitig was trained on
    the FLEURS train split.
    """
    better = mediaspeech.demonstrated and mediaspeech.estimate > 0
    return better and not (fleurs.demonstrated and fleurs.estimate < 0)


def loses_nothing_relevant(*gains: Gain) -> bool:
    """Whether the data rule out a loss of more than one point, so that a cheaper model will do."""
    return all(gain.low >= -MAX_POSSIBLE_LOSS["tr-fleurs"] for gain in gains)
