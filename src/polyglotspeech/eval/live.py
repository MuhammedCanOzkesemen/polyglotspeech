"""What a person sees while speaking, replayed from measured times.

A model without a streaming mode can still show live text: it hears everything from the beginning
again and again. The study measures text and computing time once for every beginning of a recording
(0.5 s, 1 s, 1.5 s, ...). This module replays from these readings what appears on the screen and
when, for any interval between two attempts. The replay has one GPU, so an attempt starts only when
the one before has finished, and the final text has to wait for it as well.

Two attempts that agree make a word "fixed", as in https://arxiv.org/abs/2307.14743 (Whisper
Streaming). Changes are counted as in https://arxiv.org/abs/2004.03643 ("normalized erasure").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

GRID_SECONDS = 0.5  # distance of the measured beginnings


@dataclass(frozen=True, slots=True)
class Reading:
    """One attempt to transcribe the beginning of a recording."""

    words: tuple[str, ...]
    seconds: float  # computing time of the model
    speech: bool = True  # whether the speech detector had found somebody
    detector_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Shown:
    """The words on the screen from a moment on. The first ``fixed`` of them no longer change."""

    at: float
    words: tuple[str, ...]
    fixed: int


@dataclass(frozen=True, slots=True)
class Replay:
    shown: tuple[Shown, ...]  # the preview only, without the final text
    final_at: float
    attempts: int
    computing_seconds: float  # previews, without the final text


def common_beginning(first: Sequence[str], second: Sequence[str]) -> int:
    """Number of equal words at the beginning."""
    count = 0
    for one, other in zip(first, second, strict=False):
        if one != other:
            break
        count += 1
    return count


def replay(
    beginnings: Mapping[int, Reading],
    final: Reading,
    duration: float,
    interval: float,
    *,
    gate: bool = True,
) -> Replay:
    """Follow one recording.

    Args:
        beginnings: The reading of the first ``number * GRID_SECONDS`` seconds, by number.
        final: The reading of the whole recording.
        duration: Its length in seconds.
        interval: New sound that an attempt waits for, a multiple of the grid.
        gate: Transcribe only after the speech detector found somebody.
    """
    clock, heard, attempts, computing = 0.0, 0.0, 0, 0.0
    shown: list[Shown] = []
    before: tuple[str, ...] = ()
    fixed: tuple[str, ...] = ()
    while (start := max(clock, heard + interval)) < duration:
        # Sound that came while the last attempt was running is used at once.
        number = int(start / GRID_SECONDS + 1e-9)
        heard = number * GRID_SECONDS
        reading = beginnings[number]
        clock = start + (reading.detector_seconds if gate else 0.0)
        computing += clock - start
        if gate and not reading.speech:
            continue
        clock += reading.seconds
        computing += reading.seconds
        attempts += 1
        agreed = common_beginning(before, reading.words)
        fixed += reading.words[len(fixed) : agreed]
        shown.append(Shown(clock, fixed + reading.words[len(fixed) :], len(fixed)))
        before = reading.words
    return Replay(tuple(shown), max(clock, duration) + final.seconds, attempts, computing)


def changed_words(shown: Sequence[Shown], final: Sequence[str]) -> int:
    """Words that were on the screen and then changed or disappeared, up to the final text."""
    texts = [*(state.words for state in shown), tuple(final)]
    changes = 0
    for now, later in pairwise(texts):
        same = common_beginning(now, later)
        # A word that only grows is still being written.
        if same == len(now) - 1 and len(later) > same and later[same].startswith(now[same]):
            same += 1
        changes += len(now) - same
    return changes


def wrong_words(shown: Sequence[str], reference: Sequence[str]) -> int:
    """Mistakes among the words so far. Words of the reference that are still missing are none.

    The edit distance to the beginning of the reference that fits best.
    """
    row = list(range(len(reference) + 1))
    for number, word in enumerate(shown, start=1):
        diagonal, row[0] = row[0], number
        for place, expected in enumerate(reference, start=1):
            best = min(row[place] + 1, row[place - 1] + 1, diagonal + (word != expected))
            diagonal, row[place] = row[place], best
    return min(row)


def first_time(shown: Sequence[Shown], *, fixed: bool = False) -> float | None:
    """When the first word, or the first fixed word, appeared."""
    return next((s.at for s in shown if (s.fixed if fixed else len(s.words))), None)


def word_delays(shown: Sequence[Shown], onset: float, end: float) -> list[float]:
    """For every word of the last preview: from its end in the sound until it stayed on the screen.

    The place of a word in the sound is estimated: words are spread evenly between onset and end.
    The error is the same for every system, so the values are for comparison only.
    """
    if not shown or not shown[-1].words:
        return []
    last = shown[-1].words
    since = [0.0] * len(last)
    same_before = 0
    for state in shown:
        same = common_beginning(state.words, last)
        for place in range(same_before, same):
            since[place] = state.at
        same_before = same
    heard = [onset + (place + 1) / len(last) * (end - onset) for place in range(len(last))]
    return [at - spoken for at, spoken in zip(since, heard, strict=True)]


def failed_limits(ours: Mapping[str, Any], streaming: Mapping[str, Any]) -> list[str]:
    """The limits of docs/live-preview.md that a setting misses, by the names of the summary.

    The limits were fixed before the measurement, for one attempt every second. For any other
    interval the answer says what the numbers are, and does not turn it into the planned test.
    """
    calm = ours["changes_per_word"] <= 0.2  # otherwise only fixed words are shown
    median, late = ours["first_text" if calm else "first_fixed_text"]
    kept = {
        "wrong_in_preview": ours["wrong_in_preview"] <= streaming["wrong_in_preview"] / 2,
        "first_text": median <= 2.0 and late <= 3.0,
        "fixed_but_changed": ours["fixed_but_changed"] <= 2.0,
        "real_time_factor_preview": ours["real_time_factor_preview"] <= 0.7,
        "waits_for_preview": ours["waits_for_preview"][0] <= 0.5,
    }
    return [name for name, passed in kept.items() if not passed]
