"""Which recordings the training of Nano gets, in which batches, and which labels are used.

Rules: docs/nano-training-plan.md. Nothing here needs a GPU or a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.languages import Language

VIDEOS, SENTENCES, ENGLISH = "videos", "sentences", "English"
# Shares of the speech in one pass, fixed in docs/polish-finetuning-feasibility.md, section 7.
SHARES = {VIDEOS: 0.4, SENTENCES: 0.5, ENGLISH: 0.1}
MOST_DIFFERENT = {VIDEOS: 0.5, SENTENCES: 0.1, ENGLISH: 0.1}  # words, of the longer text
WARM_UP = 0.05


@dataclass(frozen=True, slots=True)
class Clip:
    """One piece of speech with a label. ``number`` is its place in the caller's list."""

    number: int
    group: str
    language: Language
    seconds: float


def usable_label(group: str, known: str, label: str) -> bool:
    """Whether a label of the 2B model is used, by normalised texts.

    The known text of a video was written by Whisper, so the label may differ from up to half of
    it. The other texts were written by people: there it may differ from a tenth.
    """
    if not label:
        return False
    longer = max(len(known.split()), len(label.split()))
    return word_errors(known, label).errors <= MOST_DIFFERENT[group] * longer


def passes(clips: Sequence[Clip], count: int, rng: np.random.Generator) -> list[list[Clip]]:
    """Every pass has all sentences, and as much of the other groups as `SHARES` allows.

    Of those, every clip is used once before one is used again, and no pass has a clip twice.

    Raises:
        ValueError: If a group has no clip.
    """
    groups = {name: [clip for clip in clips if clip.group == name] for name in SHARES}
    if empty := [name for name, members in groups.items() if not members]:
        raise ValueError(f"No recordings of: {', '.join(empty)}")
    of_sentences = sum(clip.seconds for clip in groups[SENTENCES])
    waiting: dict[str, list[Clip]] = {name: [] for name in SHARES}
    result = []
    for _ in range(count):
        chosen = list(groups[SENTENCES])
        for name in (VIDEOS, ENGLISH):
            wanted = of_sentences * SHARES[name] / SHARES[SENTENCES]
            drawn: list[Clip] = []
            seconds = 0.0
            while seconds < wanted and len(drawn) < len(groups[name]):
                if not waiting[name]:
                    used = {clip.number for clip in drawn}
                    order = [groups[name][place] for place in rng.permutation(len(groups[name]))]
                    waiting[name] = [clip for clip in order if clip.number not in used]
                drawn.append(waiting[name].pop())
                seconds += drawn[-1].seconds
            chosen += drawn
        result.append(chosen)
    return result


def batches(
    clips: Sequence[Clip], rng: np.random.Generator, padded_seconds: float, most: int
) -> list[list[Clip]]:
    """Clips of one language and nearly one length, up to ``padded_seconds`` with their padding."""
    found: list[list[Clip]] = []
    for language in sorted({clip.language for clip in clips}):
        batch: list[Clip] = []
        for clip in sorted(
            (clip for clip in clips if clip.language == language), key=lambda clip: clip.seconds
        ):
            if batch and (len(batch) == most or (len(batch) + 1) * clip.seconds > padded_seconds):
                found.append(batch)
                batch = []
            batch.append(clip)
        found.append(batch)
    return [found[place] for place in rng.permutation(len(found))]


def rate_at(step: int, steps: int, highest: float) -> float:
    """Learning rate of a step, counted from 1: up during the first 5%, then down in a line."""
    rising = max(1, round(WARM_UP * steps))
    if step <= rising:
        return highest * step / rising
    return highest * (steps - step + 1) / (steps - rising + 1)
