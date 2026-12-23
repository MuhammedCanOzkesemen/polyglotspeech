"""Choosing an engine: the rule, fixed before the measurement (docs/robustness-plan.md, section 9).

An engine must not make a model less accurate, the system must answer in time, and a change must
be worth its effort. Like :mod:`polyglotspeech.eval.selection`, it proposes; people decide.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from polyglotspeech.eval.errors import REPETITION

# The largest WER loss against transformers that the 95% interval may still contain.
MAX_POSSIBLE_LOSS = 0.005
MIN_TIME_SAVED = 0.15
MIN_MEMORY_SAVED = 0.30
# What is saved on one side must not be paid for on the other.
MAX_EXTRA_COST = 0.10


def accuracy_checks(report: Mapping[str, Any]) -> dict[str, bool]:
    """Judge a report of ``polyglotspeech compare``: transformers against another engine."""
    loops = {
        role: len(report["errors"][role]["decoding_failures"][REPETITION])
        for role in ("baseline", "candidate")
    }
    return {
        "loss ruled out": report["wer"]["difference"]["high"] <= MAX_POSSIBLE_LOSS,
        "no more loops": loops["candidate"] <= loops["baseline"],
    }


@dataclass(frozen=True, slots=True)
class SystemCost:
    """Median waiting time of one user by language, and the memory of the whole system."""

    median_seconds: Mapping[str, float]
    memory_gb: float


def is_worthwhile(candidate: SystemCost, current: SystemCost) -> bool:
    """Whether a candidate saves enough. The slowest language counts: its users wait longest."""
    time = max(candidate.median_seconds.values()) / max(current.median_seconds.values())
    memory = candidate.memory_gb / current.memory_gb
    saves = time <= 1 - MIN_TIME_SAVED or memory <= 1 - MIN_MEMORY_SAVED
    return saves and max(time, memory) <= 1 + MAX_EXTRA_COST


def propose_system(costs: Mapping[str, SystemCost], passed: Mapping[str, bool]) -> str | None:
    """Go through the systems in order of preference and change only for a worthwhile gain.

    Args:
        costs: Every measured system, the preferred one first.
        passed: Whether a system kept its accuracy and its time limits.

    Returns:
        The proposed system, or None if no system passed.
    """
    choice: str | None = None
    for name, cost in costs.items():
        if passed[name] and (choice is None or is_worthwhile(cost, costs[choice])):
            choice = name
    return choice
