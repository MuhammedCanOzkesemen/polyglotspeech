"""Choose recordings for a Polish fine-tuning, with every speaker in one set only.

Reads only text and speaker columns, not the sound, and never a test file. Prints totals. The list
of recordings goes to a file that stays out of the repository, because VoxPopuli holds speeches of
politicians. The same revision and seed always give the same list, and its SHA-256 proves it.

    python scripts/polish_training_data.py LIST.jsonl SUMMARY.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from polyglotspeech.data import FLEURS_REPO_ID, FLEURS_REVISION, MLS_REPO_ID, MLS_REVISION
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

SEED = 20_261_225
VOXPOPULI = ("facebook/voxpopuli", "42f01879c780b4a2e90ec0b4f616c2ece526e4f1")
COMMANDS = ("FBK-MT/Speech-MASSIVE", "ff792febc16187a21e5bca38fb02a55daf91dc05")
SELECTION_SPEAKERS = 20  # of the parliament: they choose the checkpoint and are never trained on
PER_SPEAKER = {"parliament": 30, "books": 300}
PER_SELECTION_SPEAKER = 10
SHARED_WORDS = 8  # a text that shares so many words in a row with evaluation data is left out
WORDS_PER_SECOND = 2.2  # median of the sample in docs/e3-data-review.md, where no length is given


@dataclass(frozen=True, slots=True)
class Item:
    source: str
    file: str
    row: int
    speaker: str
    text: str
    seconds: float


def read(source: tuple[str, str], file: str, columns: Sequence[str]) -> list[dict[str, Any]]:
    repository, revision = source
    with HfFileSystem().open(f"datasets/{repository}@{revision}/{file}", "rb") as stream:
        rows: list[dict[str, Any]] = pq.read_table(stream, columns=list(columns)).to_pylist()
    return rows


def parliament() -> list[Item]:
    items, seen = [], set()
    for part in range(6):
        file = f"pl/train-0000{part}-of-00006.parquet"
        for row, found in enumerate(
            read(VOXPOPULI, file, ["raw_text", "normalized_text", "speaker_id"])
        ):
            text, speaker = found["raw_text"].strip(), found["speaker_id"]
            words = normalize(text, Language.POLISH)
            usable = (
                speaker not in (None, "", "None")
                and words == normalize(found["normalized_text"], Language.POLISH)
                and re.fullmatch(r"[A-ZĄĆĘŁŃÓŚŹŻ].*[.?!]", text)
                and not re.search(r"[\"„”«»]", text)
                and len(words.split()) >= 3
                and words not in seen
            )
            if usable:
                seen.add(words)
                seconds = len(words.split()) / WORDS_PER_SECOND
                items.append(Item("parliament", file, row, str(speaker), text, seconds))
    return items


def books() -> list[Item]:
    """The nine hours that the authors chose for small experiments, from nine of eleven speakers."""
    file = "polish/9_hours-00000-of-00001.parquet"
    rows = read((MLS_REPO_ID, MLS_REVISION), file, ["transcript", "speaker_id", "audio_duration"])
    return [
        Item("books", file, row, str(f["speaker_id"]), f["transcript"], f["audio_duration"])
        for row, f in enumerate(rows)
    ]


def sentences(split: str) -> list[Item]:
    file = f"parquet-data/pl_pl/{split}-00000-of-00001.parquet"
    rows = read((FLEURS_REPO_ID, FLEURS_REVISION), file, ["raw_transcription", "num_samples"])
    return [
        Item("sentences", file, row, "", f["raw_transcription"], f["num_samples"] / 16_000)
        for row, f in enumerate(rows)
    ]


def evaluation_texts() -> list[str]:
    """Texts of validation data that later decide something. No test file is opened."""
    texts = [item.text for item in sentences("validation")]
    source = (MLS_REPO_ID, MLS_REVISION)
    texts += [
        r["transcript"] for r in read(source, "polish/dev-00000-of-00001.parquet", ["transcript"])
    ]
    for part in range(2):
        file = f"pl-PL/validation-0000{part}-of-00002.parquet"
        texts += [r["utt"] for r in read(COMMANDS, file, ["utt"])]
    return texts


def sequences(texts: Iterable[str], size: int = SHARED_WORDS) -> set[tuple[str, ...]]:
    found = set()
    for text in texts:
        words = normalize(text, Language.POLISH).split()
        found.update(tuple(words[i : i + size]) for i in range(len(words) - size + 1))
    return found


def limited(items: Sequence[Item], count: int, rng: np.random.Generator) -> list[Item]:
    """At most ``count`` recordings of each speaker, drawn at random."""
    voices: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        voices[item.speaker].append(item)
    return [
        voices[speaker][i]
        for speaker in sorted(voices)
        for i in sorted(rng.permutation(len(voices[speaker]))[:count])
    ]


def totals(items: Sequence[Item]) -> dict[str, Any]:
    speakers = Counter(item.speaker for item in items if item.speaker)
    shares = np.array(list(speakers.values())) / max(1, sum(speakers.values()))
    return {
        "recordings": len(items),
        "hours": round(sum(item.seconds for item in items) / 3600, 2),
        "speakers": len(speakers) or None,
        "largest_share": round(float(shares.max()), 3) if speakers else None,
        "effective_speakers": round(1 / float((shares**2).sum()), 1) if speakers else None,
        "different_words": len(
            {w for item in items for w in normalize(item.text, Language.POLISH).split()}
        ),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    known = evaluation_texts()
    reserved = sequences(known)
    # The check itself is checked: a validation text inside a longer one has to be found.
    longest = max(known, key=len)
    if not sequences([f"Panie przewodniczący, {longest} Dziękuję."]) & reserved:
        raise AssertionError("The search for shared texts does not work")
    print(len(known), "validation texts,", len(reserved), "sequences of", SHARED_WORDS, "words")

    def free(items: list[Item]) -> list[Item]:
        kept = [item for item in items if not sequences([item.text]) & reserved]
        print(items[0].source, len(items), "usable,", len(items) - len(kept), "share a text")
        return kept

    speeches = free(parliament())
    often = Counter(item.speaker for item in speeches)
    candidates = sorted(speaker for speaker, n in often.items() if n >= PER_SELECTION_SPEAKER)
    held = set(rng.choice(candidates, SELECTION_SPEAKERS, replace=False).tolist())
    sets = {
        "train": [
            *limited(
                [i for i in speeches if i.speaker not in held], PER_SPEAKER["parliament"], rng
            ),
            *limited(free(books()), PER_SPEAKER["books"], rng),
            *free(sentences("train")),
        ],
        "select": limited([i for i in speeches if i.speaker in held], PER_SELECTION_SPEAKER, rng),
    }
    shared = {i.speaker for i in sets["train"] if i.speaker} & {i.speaker for i in sets["select"]}
    if shared:
        raise AssertionError("A speaker is in both sets")

    lines = [
        json.dumps({"set": name} | asdict(item), ensure_ascii=False, sort_keys=True) + "\n"
        for name, items in sets.items()
        for item in items
    ]
    listing = "".join(lines).encode()
    Path(sys.argv[1]).write_bytes(listing)
    summary: dict[str, Any] = {"seed": SEED, "sha256": hashlib.sha256(listing).hexdigest()}
    for name, items in sets.items():
        summary[name] = {"all": totals(items)} | {
            source: totals([i for i in items if i.source == source])
            for source in dict.fromkeys(i.source for i in items)
        }
    Path(sys.argv[2]).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for size in (4, 6):
        held_out = sequences(known, size)
        near = sum(bool(sequences([i.text], size) & held_out) for i in sets["train"])
        print(near, "training texts share", size, "words in a row with validation data")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
