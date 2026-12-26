"""The choice among checkpoints of Nano, and the eight success criteria.

The criteria are fixed in docs/polish-finetuning-feasibility.md, section 6, and the choice in
docs/nano-training-plan.md. Both were written before any training. They are not changed here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np

from polyglotspeech.eval.metrics import word_errors

Row = dict[str, Any]
Rates = Mapping[str, float]
START, TRAINED = "start", "trained"
COMMANDS, READ, BOOKS, TELEPHONE = "commands", "sentences", "books", "telephone"
ENGLISH, SOUNDS = "English", "sounds"
# Commands of the first studies of live text. They were never part of the 1,864 of the criterion.
EARLIER, EARLIER_COMMANDS = "earlier commands", 160
# How many recordings the table needs. A smaller table must not decide anything.
EXPECTED = {COMMANDS: 1864, READ: 338, BOOKS: 512, TELEPHONE: 562, ENGLISH: 394, SOUNDS: 190}
SHORT_COMMANDS = 360  # of one to three words
DRAWS = 10_000

CHOICE = ("parliament", "videos")  # these decide, with equal weight
GUARDED = ("parliament", "English")  # these must not become worse
MOST_WORSE = 0.3


def score(start: Rates, candidate: Rates) -> float | None:
    """Mean share of the errors of the start; None if a guarded set is worse by over 0.3 points."""
    if any(candidate[name] > start[name] + MOST_WORSE for name in GUARDED):
        return None
    return sum(candidate[name] / start[name] for name in CHOICE) / len(CHOICE)


def choose(start: Rates, candidates: Mapping[str, Rates]) -> str | None:
    """The candidate with the lowest score, or None if none is better than the start."""
    scores = {name: score(start, rates) for name, rates in candidates.items()}
    better = {name: value for name, value in scores.items() if value is not None and value < 1}
    return min(better, key=lambda name: better[name]) if better else None


def errors(row: Row, system: str) -> int:
    return word_errors(row["said"], row[system]["text"]).errors


def difference(rows: Sequence[Row]) -> Row:
    """Wrong words of both, and the change in points with its 95% interval, drawn over groups."""
    words = sum(len(row["said"].split()) for row in rows)
    before = sum(errors(row, START) for row in rows)
    after = sum(errors(row, TRAINED) for row in rows)
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        groups[row["group"]][0] += errors(row, TRAINED) - errors(row, START)
        groups[row["group"]][1] += len(row["said"].split())
    table = np.array(list(groups.values()))
    drawn = np.random.default_rng(29).multinomial(
        len(table), np.full(len(table), 1 / len(table)), size=DRAWS
    )
    sums = drawn @ table
    low, high = np.quantile(100 * sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return {
        "recordings": len(rows),
        "groups": len(table),
        "words": words,
        "wrong": [before, after],
        "wer": [round(100 * before / words, 2), round(100 * after / words, 2)],
        "points": 100 * (after - before) / words,
        "interval": [float(low), float(high)],
    }


def _not_worse(found: Row, most: float, highest: float) -> bool:
    return bool(found["points"] <= most and found["interval"][1] < highest)


def judge(rows: Sequence[Row], megabytes: Mapping[str, float]) -> Row:
    """The table of criteria. ``met`` holds the eight answers; the other values explain them."""
    every_command = [row for row in rows if row["set"] in (COMMANDS, EARLIER)]
    rows = [row for row in rows if row["set"] in EXPECTED]
    sets = {name: [row for row in rows if row["set"] == name] for name in EXPECTED}
    short = [row for row in sets[COMMANDS] if row["short"]]
    spoken = {name: difference(members) for name, members in sets.items() if name != SOUNDS}
    of_short = difference(short)
    commands = spoken[COMMANDS]

    def with_text(members: Sequence[Row], system: str) -> int:
        return sum(bool(row[system]["text"]) for row in members)

    empty = [len(short) - with_text(short, system) for system in (START, TRAINED)]
    invented = [with_text(sets[SOUNDS], system) for system in (START, TRAINED)]
    loops = sum(row[TRAINED]["loop"] and not row[START]["loop"] for row in rows)
    seconds = [median(row[system]["seconds"] for row in rows) for system in (START, TRAINED)]
    met = {
        "1 commands": commands["wrong"][1] <= 0.9 * commands["wrong"][0]
        and commands["interval"][1] < 0,
        "2 short commands": of_short["wrong"][1] <= of_short["wrong"][0],
        "3 nothing written": empty[1] <= empty[0] + 2,
        "4 sentences and books": _not_worse(spoken[READ], 0.3, 1.0)
        and _not_worse(spoken[BOOKS], 0.3, 1.0),
        "5 telephone": _not_worse(spoken[TELEPHONE], 0.5, 1.5),
        "6 English": _not_worse(spoken[ENGLISH], 0.3, 1.0),
        "7 invented text": invented[1] <= invented[0] + 2,
        "8 loops, speed, size": loops == 0
        and seconds[1] <= 1.05 * seconds[0]
        and megabytes[TRAINED] <= 1.05 * megabytes[START],
    }
    complete = len(short) == SHORT_COMMANDS and all(
        len(members) == EXPECTED[name] for name, members in sets.items()
    )
    unread = [row for row in sets[COMMANDS] if not row["read_before"]]
    return {
        "complete": complete,
        "met": met,
        "success": complete and all(met.values()),
        "sets": spoken | {"short commands": of_short},
        "all_commands": difference(every_command),
        "commands_never_read_by_nano": difference(unread) if unread else None,
        "nothing_written": empty,
        "text_for_sounds": invented,
        "new_loops": loops,
        "median_seconds": [round(value, 3) for value in seconds],
        "megabytes": dict(megabytes),
    }
