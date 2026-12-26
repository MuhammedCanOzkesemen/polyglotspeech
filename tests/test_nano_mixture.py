"""Which recordings Nano is trained on, in which order, and with which labels."""

from __future__ import annotations

import numpy as np
import pytest

from polyglotspeech.languages import Language
from polyglotspeech.train.mixture import (
    ENGLISH,
    SENTENCES,
    VIDEOS,
    Clip,
    batches,
    passes,
    rate_at,
    usable_label,
)


def _clips() -> list[Clip]:
    rng = np.random.default_rng(1)
    plan = [(VIDEOS, 400, 3.0), (SENTENCES, 100, 10.0), (ENGLISH, 60, 9.0)]
    clips: list[Clip] = []
    for group, count, longest in plan:
        language = Language.ENGLISH if group == ENGLISH else Language.POLISH
        for seconds in rng.uniform(1, longest, count):
            clips.append(Clip(len(clips), group, language, float(seconds)))
    return clips


@pytest.mark.parametrize(
    ("group", "known", "label", "usable"),
    [
        (SENTENCES, "mam dwa koty", "mam dwa koty", True),
        (SENTENCES, "mam dwa koty", "mam dwa psy", False),
        (SENTENCES, "a b c d e f g h i j", "a b c d e f g h i k", True),  # exactly a tenth
        (SENTENCES, "a b c d e f g h i", "a b c d e f g h k", False),
        (SENTENCES, "tak", "", False),
        (ENGLISH, "two cats", "two cat", False),
        (VIDEOS, "mam dwa koty i psa", "mam dwa kota i psa", True),
        (VIDEOS, "mam dwa", "mam trzy", True),  # exactly half
        (VIDEOS, "mam dwa koty", "nie mam psa", False),
        (VIDEOS, "tak", "tak tak tak", False),
        (VIDEOS, "tak", "", False),
    ],
)
def test_labels(group: str, known: str, label: str, usable: bool) -> None:
    assert usable_label(group, known, label) is usable


def test_a_pass_has_the_planned_shares() -> None:
    first, second = passes(_clips(), 2, np.random.default_rng(3))
    for chosen in (first, second):
        assert len({clip.number for clip in chosen}) == len(chosen)
        seconds = {
            group: sum(clip.seconds for clip in chosen if clip.group == group)
            for group in (VIDEOS, SENTENCES, ENGLISH)
        }
        shares = {group: value / sum(seconds.values()) for group, value in seconds.items()}
        assert shares[SENTENCES] == pytest.approx(0.5, abs=0.02)
        assert shares[VIDEOS] == pytest.approx(0.4, abs=0.02)
        assert shares[ENGLISH] == pytest.approx(0.1, abs=0.02)
    # No video is used again before every other one was used.
    used = {clip.number for clip in first + second if clip.group == VIDEOS}
    assert used == {clip.number for clip in _clips() if clip.group == VIDEOS}


def test_the_seed_decides_the_order() -> None:
    def numbers(seed: int) -> list[list[int]]:
        return [[c.number for c in p] for p in passes(_clips(), 2, np.random.default_rng(seed))]

    assert numbers(1) == numbers(1) != numbers(2)


def test_a_missing_group_is_an_error() -> None:
    clips = [clip for clip in _clips() if clip.group != ENGLISH]
    with pytest.raises(ValueError, match="English"):
        passes(clips, 1, np.random.default_rng(1))


def test_batches_fit_into_memory() -> None:
    clips = _clips()
    found = batches(clips, np.random.default_rng(1), 48, 16)
    assert sorted(clip.number for batch in found for clip in batch) == [c.number for c in clips]
    for batch in found:
        assert len(batch) <= 16
        assert len(batch) * max(clip.seconds for clip in batch) <= 48
        assert len({clip.language for clip in batch}) == 1
    alone = [Clip(0, VIDEOS, Language.POLISH, 60.0)]
    assert batches(alone, np.random.default_rng(1), 48, 16) == [alone]


def test_the_learning_rate_rises_and_falls() -> None:
    rates = [rate_at(step, 200, 5e-5) for step in range(1, 201)]
    assert rates[9] == max(rates) == 5e-5
    assert rates[:10] == sorted(rates[:10])
    assert rates[9:] == sorted(rates[9:], reverse=True)
    assert 0 < rates[-1] < 1e-6
