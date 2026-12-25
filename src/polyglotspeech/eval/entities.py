"""Are names, places and dates found, and how many are lost by recognition errors?

A mention is a kind with its normalised words. Positions are not compared, because the correct
text and a transcript have different ones.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

# Names of the marks in Speech-MASSIVE and SLURP. All others are neither right nor wrong.
KINDS = {
    "person": "person",
    "place_name": "place",
    "date": "date",
    "time": "time",
    "business_name": "organisation",
}
MAIN_KINDS = ("person", "place", "date")  # the decision in docs/entities-plan.md is about them
RESAMPLES = 4_000
_MARK = re.compile(r"\[(\w+) : ([^\]]+)\]")

Words = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Mention:
    kind: str
    words: Words


@dataclass(frozen=True, slots=True)
class Marked:
    """A sentence whose entities were marked by a person."""

    text: str
    mentions: tuple[Mention, ...]
    other: tuple[Words, ...]  # words of the marks that this project does not evaluate


@dataclass(frozen=True, slots=True)
class Count:
    right: int = 0
    found: int = 0
    marked: int = 0

    def __add__(self, more: Count) -> Count:
        return Count(self.right + more.right, self.found + more.found, self.marked + more.marked)

    @property
    def precision(self) -> float:
        return self.right / self.found if self.found else 0.0

    @property
    def recall(self) -> float:
        return self.right / self.marked if self.marked else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.right / (self.found + self.marked) if self.found + self.marked else 0.0


def plain_text(marked: str) -> str:
    return " ".join(_MARK.sub(r"\2", marked).split())


def to_mention(kind: str, text: str, language: Language) -> Mention:
    return Mention(kind, tuple(normalize(text, language).split()))


def read_marks(marked: str, language: Language) -> Marked:
    """Read a text as in "obudź mnie [date : jutro]"."""
    found = [(kind, to_mention(kind, text, language).words) for kind, text in _MARK.findall(marked)]
    return Marked(
        plain_text(marked),
        tuple(Mention(KINDS[kind], words) for kind, words in found if kind in KINDS),
        tuple(words for kind, words in found if kind not in KINDS),
    )


def contains(words: Words, part: Words) -> bool:
    size = len(part)
    return any(words[start : start + size] == part for start in range(len(words) - size + 1))


def count(
    sentence: Marked, found: Sequence[Mention], kinds: Iterable[str], *, overlap: bool = False
) -> Count:
    """Compare what was found with the marks.

    Args:
        sentence: The marks of a person.
        found: The finds of a tagger. One inside a mark of another kind is ignored: "santana" in
            a list of songs is a person as well.
        kinds: The kinds that count.
        overlap: One common word is enough, so that "o piątej" is right for "piątej".
    """
    wanted = set(kinds)
    left = [mention for mention in sentence.mentions if mention.kind in wanted]
    marked, right, relevant = len(left), 0, 0
    for find in found:
        if find.kind not in wanted or not find.words:
            continue
        same = next(
            (
                mention
                for mention in left
                if mention.kind == find.kind
                and (
                    bool(set(mention.words) & set(find.words))
                    if overlap
                    else mention.words == find.words
                )
            ),
            None,
        )
        if same is not None:
            left.remove(same)
            right += 1
        elif any(contains(other, find.words) for other in sentence.other):
            continue
        relevant += 1
    return Count(right, relevant, marked)


def f1_interval(
    counts: Mapping[str, Count], less: Mapping[str, Count] | None = None
) -> tuple[float, float]:
    """95% interval of F1, or of its difference to ``less``, drawn over speakers.

    Args:
        counts: The counts of every speaker.
        less: The counts of another tagger for the same speakers.
    """

    def values(source: Mapping[str, Count]) -> npt.NDArray[np.float64]:
        table = [[source[name].right, source[name].found + source[name].marked] for name in counts]
        drawn = np.array(table)[order].sum(axis=1)
        result: npt.NDArray[np.float64] = 2 * drawn[:, 0] / np.maximum(1, drawn[:, 1])
        return result

    order = np.random.default_rng(17).integers(len(counts), size=(RESAMPLES, len(counts)))
    drawn = values(counts) - (values(less) if less is not None else 0.0)
    low, high = np.quantile(drawn, [0.025, 0.975])
    return float(low), float(high)


def first_half(speakers: Iterable[str]) -> frozenset[str]:
    """The speakers on which labels and thresholds are chosen. The others give the result."""
    order = sorted(set(speakers), key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    return frozenset(order[: len(order) // 2])


def loss(mention: Mention, written: Words, said: Words) -> str:
    """Why a mention that the tagger finds in the correct text is not found in the transcript."""
    if contains(written, mention.words):
        return "only the words around it"
    if any(any(letter.isdigit() for letter in word) for word in written):
        return "number format"

    def similar(word: str) -> bool:
        stem = word[: max(3, round(0.6 * len(word)))]
        return any(other.startswith(stem) for other in written)

    if all(similar(word) for word in mention.words):
        return "only the ending"
    return "a word is missing" if len(written) < len(said) else "a word is wrong"


class WordList:
    """Finds what was marked in other sentences: the lower limit that a model has to beat."""

    def __init__(self, sentences: Sequence[Marked], language: Language) -> None:
        self.language = language
        texts = [tuple(normalize(sentence.text, language).split()) for sentence in sentences]
        kinds: dict[Words, Counter[str]] = {}
        for sentence in sentences:
            for mention in sentence.mentions:
                kinds.setdefault(mention.words, Counter())[mention.kind] += 1
        self.known: dict[Words, str] = {}
        for words, seen in kinds.items():
            kind, times = seen.most_common(1)[0]
            # "marca" is a date only if it mostly is one.
            if words and 2 * times >= sum(contains(text, words) for text in texts):
                self.known[words] = kind
        self.longest = max(map(len, self.known), default=0)

    def find(self, text: str) -> list[Mention]:
        words = tuple(normalize(text, self.language).split())
        found, start = [], 0
        while start < len(words):
            for size in range(min(self.longest, len(words) - start), 0, -1):
                part = words[start : start + size]
                if part in self.known:
                    found.append(Mention(self.known[part], part))
                    start += size
                    break
            else:
                start += 1
        return found


def by_speaker(
    sentences: Sequence[tuple[str, Marked]],
    finds: Sequence[Sequence[Mention]],
    measure: Callable[[Marked, Sequence[Mention]], Count],
) -> dict[str, Count]:
    result: dict[str, Count] = {}
    for (speaker, sentence), found in zip(sentences, finds, strict=True):
        result[speaker] = result.get(speaker, Count()) + measure(sentence, found)
    return result
