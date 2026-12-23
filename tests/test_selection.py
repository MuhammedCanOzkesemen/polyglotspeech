from __future__ import annotations

from itertools import permutations
from typing import Any

import pytest

from polyglotspeech.eval.selection import (
    ACCURACY,
    COST,
    MAX_POSSIBLE_LOSS,
    OPEN,
    SAME_MODEL,
    Cost,
    Gain,
    Proposal,
    beats,
    is_cheaper,
    loses_nothing_relevant,
    propose,
    replaces_turkish_default,
)

SAME = Gain(0.0, -0.005, 0.005, demonstrated=False)
UNCLEAR = Gain(0.0, -0.05, 0.05, demonstrated=False)


def _shown(points: float) -> Gain:
    """A demonstrated gain (or, if negative, loss) in percentage points."""
    value = points / 100
    return Gain(value, value - 0.001, value + 0.001, demonstrated=True)


def _gains(default: Gain = SAME, **changes: Gain) -> dict[str, Gain]:
    return {name: changes.get(name.replace("-", "_"), default) for name in MAX_POSSIBLE_LOSS}


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        (_gains(), False),
        (_gains(pl_fleurs=_shown(1)), True),
        (_gains(pl_babble=_shown(3)), True),
        # Polish sets that disagree show no winner.
        (_gains(pl_fleurs=_shown(3), pl_mls=_shown(-1)), False),
        # A Polish gain outweighs a smaller loss elsewhere, but not a larger one.
        (_gains(pl_fleurs=_shown(2), tr_fleurs=_shown(-1)), True),
        (_gains(pl_fleurs=_shown(1), tr_fleurs=_shown(-2)), False),
        # A gain in babble alone does not pay for a loss in another language.
        (_gains(pl_babble=_shown(5), en_fleurs=_shown(-1)), False),
        # Without a Polish difference the other languages decide.
        (_gains(tr_fleurs=_shown(1)), True),
        (_gains(tr_fleurs=_shown(2), en_fleurs=_shown(-1)), False),
        (_gains(pl_mls=_shown(-1), tr_fleurs=_shown(5)), False),
    ],
)
def test_beats(gains: dict[str, Gain], expected: bool) -> None:
    assert beats(gains) is expected


@pytest.mark.parametrize(
    ("ours", "theirs", "expected"),
    [
        (Cost(1.0, 2.0), Cost(2.0, 2.0), True),
        (Cost(1.0, 2.1), Cost(2.0, 2.0), True),  # 5% more memory counts as the same
        (Cost(1.0, 3.0), Cost(2.0, 2.0), False),  # faster but larger: not simply cheaper
        (Cost(1.0, 2.0), Cost(1.05, 2.0), False),
    ],
)
def test_is_cheaper(ours: Cost, theirs: Cost, expected: bool) -> None:
    assert is_cheaper(ours, theirs) is expected


FAST, MIDDLE, SLOW = Cost(0.5, 2.0), Cost(1.0, 2.0), Cost(2.0, 4.0)


def _propose(
    ab: dict[str, Gain], ac: dict[str, Gain], bc: dict[str, Gain], *costs: Cost
) -> Proposal:
    gains = {("a", "b"): ab, ("a", "c"): ac, ("b", "c"): bc}
    return propose(gains, dict(zip("abc", costs, strict=True)))


def test_a_demonstrated_polish_gain_wins_whatever_it_costs() -> None:
    better = _gains(pl_fleurs=_shown(2))
    assert _propose(better, better, _gains(), SLOW, FAST, MIDDLE) == Proposal(("a",), ACCURACY)


def test_cost_decides_only_if_a_relevant_loss_is_ruled_out() -> None:
    same, unclear = _gains(), _gains(UNCLEAR)
    assert _propose(same, same, same, FAST, MIDDLE, SLOW) == Proposal(("a",), COST)
    # "Inconclusive" with a wide interval is not "equal".
    assert _propose(unclear, unclear, unclear, FAST, MIDDLE, SLOW) == Proposal(
        ("a", "b", "c"), OPEN
    )
    # The faster model may also be the larger one: a trade-off for people.
    assert _propose(same, same, same, Cost(0.5, 4.0), MIDDLE, MIDDLE).reason == OPEN


@pytest.mark.parametrize(
    ("name", "possible_loss", "reason"),
    [
        ("pl_fleurs", 0.009, COST),
        ("pl_fleurs", 0.011, OPEN),
        ("en_fleurs", 0.011, OPEN),
        ("tr_fleurs", 0.011, OPEN),
        ("pl_babble", 0.019, COST),
        ("pl_babble", 0.021, OPEN),
    ],
)
def test_the_limit_is_1_point_on_clean_speech_and_2_with_babble(
    name: str, possible_loss: float, reason: str
) -> None:
    gains = _gains(**{name: Gain(0.0, -possible_loss, possible_loss, demonstrated=False)})
    assert _propose(gains, gains, _gains(), FAST, MIDDLE, SLOW).reason == reason


def test_a_beaten_model_cannot_win_on_cost() -> None:
    worse = _gains(pl_mls=_shown(-1))
    assert _propose(worse, _gains(), _gains(), FAST, MIDDLE, SLOW) == Proposal(("b",), COST)


def test_models_that_beat_each_other_in_a_circle_stay_open() -> None:
    up, down = _gains(pl_fleurs=_shown(1)), _gains(pl_fleurs=_shown(-1))
    assert _propose(up, down, up, SLOW, SLOW, SLOW) == Proposal(("a", "b", "c"), OPEN)


def test_the_rule_does_not_know_the_models() -> None:
    # Renaming the candidates, or listing them in another order, only renames the outcome.
    ab, ac = _gains(pl_fleurs=_shown(2), tr_fleurs=_shown(-1)), _gains(en_fleurs=_shown(1))
    for names in permutations(("medium", "large-v3", "large-v3-turbo")):
        a, b, c = names
        gains = {(b, a): {k: g.reversed() for k, g in ab.items()}, (a, c): ac, (b, c): _gains()}
        assert propose(gains, {c: FAST, a: SLOW, b: MIDDLE}) == Proposal((a,), ACCURACY)


def test_incomplete_measurements_are_refused() -> None:
    with pytest.raises(ValueError, match="Incomplete"):
        propose({("a", "b"): {"pl-fleurs": SAME}}, {"a": FAST, "b": SLOW})
    with pytest.raises(ValueError, match="Incomplete"):
        propose({}, {"a": FAST, "b": SLOW})


def _report(conclusion: str, robust: bool | None) -> dict[str, Any]:
    difference = {"estimate": -0.02, "low": -0.03, "high": -0.01}
    return {
        "wer": {"difference": difference, "conclusion": conclusion},
        "conclusion_robust_to_block_length": robust,
    }


def test_a_gain_is_read_from_a_comparison_report() -> None:
    gain = Gain.from_report(_report("better", None))
    assert gain == Gain(0.02, 0.01, 0.03, demonstrated=True)
    assert gain.reversed() == Gain(-0.02, -0.03, -0.01, demonstrated=True)
    assert not Gain.from_report(_report("better", False)).demonstrated
    assert not Gain.from_report(_report("inconclusive", True)).demonstrated


def test_an_added_model_for_some_languages_can_only_win_on_accuracy() -> None:
    whisper, routed = Cost(1.0, 4.0), Cost(0.1, 7.5)  # memory with both models loaded

    def decide(**changes: Gain) -> Proposal:
        gains = {**_gains(**changes), "tr-fleurs": SAME_MODEL}
        return propose({("routed", "whisper"): gains}, {"routed": routed, "whisper": whisper})

    assert decide(pl_fleurs=_shown(1)) == Proposal(("routed",), ACCURACY)
    assert decide(pl_fleurs=_shown(-1)) == Proposal(("whisper",), ACCURACY)
    # It always needs more memory, so equal accuracy is not enough, however fast it is.
    assert decide().reason == OPEN


@pytest.mark.parametrize(
    ("fleurs", "mediaspeech", "expected"),
    [
        (Gain(0.02, 0.01, 0.03, True), Gain(0.001, -0.01, 0.01, False), False),
        (Gain(0.001, -0.01, 0.01, False), Gain(0.01, 0.005, 0.02, True), True),
        (Gain(-0.02, -0.03, -0.01, True), Gain(0.01, 0.005, 0.02, True), False),
        (Gain(0.0, -0.01, 0.01, False), Gain(-0.01, -0.02, -0.005, True), False),
    ],
    ids=["better only on FLEURS", "better on MediaSpeech", "worse on FLEURS", "worse"],
)
def test_mediaspeech_decides_who_takes_turkish(
    fleurs: Gain, mediaspeech: Gain, expected: bool
) -> None:
    assert replaces_turkish_default(fleurs, mediaspeech) is expected


def test_a_cheaper_model_needs_a_relevant_loss_ruled_out_everywhere() -> None:
    close, open_ = Gain(-0.003, -0.009, 0.003, False), Gain(-0.003, -0.011, 0.003, False)
    assert loses_nothing_relevant(close, close)
    assert not loses_nothing_relevant(close, open_)
