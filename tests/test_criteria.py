from __future__ import annotations

from typing import Any

import pytest

from polyglotspeech.eval.criteria import success_checks


def _report(conclusion: str, loops: list[int], scale: float = 1.0) -> dict[str, Any]:
    return {
        "candidate": {"adapter": {"scale": scale}},
        "wer": {"conclusion": conclusion},
        "errors": {"candidate": {"decoding_failures": {"repetition": loops}}},
    }


@pytest.mark.parametrize(
    ("fleurs", "mls", "expected"),
    [
        (_report("better", []), _report("inconclusive", []), [True, True, True]),
        (_report("better", []), _report("better", [3]), [True, True, False]),
        # E1 itself: no demonstrated gain, worse out of domain, looping.
        (_report("inconclusive", []), _report("worse", [63]), [False, False, False]),
        (_report("worse", [1]), _report("inconclusive", []), [False, True, False]),
    ],
)
def test_success_checks(fleurs: dict[str, Any], mls: dict[str, Any], expected: list[bool]) -> None:
    assert list(success_checks(fleurs, mls).values()) == expected


def test_reports_about_different_candidates_are_refused() -> None:
    with pytest.raises(ValueError, match="different candidates"):
        success_checks(_report("better", []), _report("better", [], scale=0.5))
