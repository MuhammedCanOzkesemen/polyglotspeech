"""Do the training data of Nano share texts, speakers or videos with anything that judges it?

Rules: docs/nano-finetuning-preparation.md, section 2. Reads texts and names of speakers, no sound
and no test file. The lists stay out of the repository.

    python scripts/training_independence.py SENTENCES.jsonl OUT.json [VIDEOS.jsonl]

SENTENCES.jsonl is the list of scripts/polish_training_data.py. VIDEOS.jsonl gets the videos of both
sets, for the training and for the choice of the checkpoint.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import polish_training_data as sentences_data
from polish_training_data import SHARED_WORDS

from polyglotspeech.data import FLEURS_REPO_ID, FLEURS_REVISION, MLS_REPO_ID, MLS_REVISION
from polyglotspeech.data.videos import SEED, read_texts, useful
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

Row = dict[str, Any]
TELEPHONE = ("PolyAI/minds14", "0c617db2d3e8c3576abdd7548af4a9f5ff41d2cb")
CHOICE_VIDEOS = 200
OWN_WORDS = 3  # shorter texts, such as "tak", are the same everywhere
TWICE_WORDS = 5


def reasons(words: str, sequences: set[tuple[str, ...]], texts: set[str]) -> list[str]:
    """Why a normalised text must not be trained on."""
    found = []
    split = words.split()
    places = range(len(split) - SHARED_WORDS + 1)
    if any(tuple(split[i : i + SHARED_WORDS]) in sequences for i in places):
        found.append("shares eight words")
    if len(split) >= OWN_WORDS and words in texts:
        found.append("same text")
    return found


def evaluation() -> dict[str, tuple[Language, list[str], set[str]]]:
    """Name of a set: language, texts, speakers."""
    read, polish, english = sentences_data.read, Language.POLISH, Language.ENGLISH
    fleurs, mls = (FLEURS_REPO_ID, FLEURS_REVISION), (MLS_REPO_ID, MLS_REVISION)
    commands = [
        row
        for part in range(2)
        for row in read(
            sentences_data.COMMANDS,
            f"pl-PL/validation-0000{part}-of-00002.parquet",
            ["utt", "speaker_id"],
        )
    ]
    books = read(mls, "polish/dev-00000-of-00001.parquet", ["transcript", "speaker_id"])
    calls = read(TELEPHONE, "pl-PL/train/0000.parquet", ["transcription"])

    def speakers(rows: list[Row]) -> set[str]:
        return {str(row["speaker_id"]) for row in rows}

    found = {
        "commands": (polish, [row["utt"] for row in commands], speakers(commands)),
        "books": (polish, [row["transcript"] for row in books], speakers(books)),
        "telephone": (polish, [row["transcription"] for row in calls], set()),
    }
    for name, code, language in (("sentences", "pl_pl", polish), ("English", "en_us", english)):
        file = f"parquet-data/{code}/validation-00000-of-00001.parquet"
        rows = read(fleurs, file, ["raw_transcription"])
        found[name] = (language, [row["raw_transcription"] for row in rows], set())
    return found


def count(texts: Iterable[str], known: dict[str, Any]) -> dict[str, dict[str, int]]:
    """For every evaluation set, how many texts share something with it."""
    listed = list(texts)
    return {
        name: dict(Counter(why for text in listed for why in reasons(text, sequences, whole)))
        for name, (sequences, whole) in known.items()
    }


def main() -> int:
    sets = evaluation()
    known: dict[str, Any] = {}
    for name, (language, texts, _) in sets.items():
        words = [normalize(text, language) for text in texts]
        known[name] = (_sequences(words), set(words))
    polish = [value for name, value in known.items() if name != "English"]

    listed = [json.loads(line) for line in Path(sys.argv[1]).read_text("utf-8").splitlines()]
    train = [row for row in listed if row["set"] == "train"]
    select = [row for row in listed if row["set"] == "select"]
    of_books = {row["speaker"] for row in train if row["source"] == "books"}
    result: Row = {"evaluation": {name: len(texts) for name, (_, texts, _) in sets.items()}}
    result["speakers in both"] = {
        "parliament, training and choice": len(
            {r["speaker"] for r in train if r["source"] == "parliament"}
            & {r["speaker"] for r in select}
        ),
        "books, training and evaluation": len(of_books & sets["books"][2]),
    }
    words_of = [normalize(row["text"], Language.POLISH) for row in train]
    result["sentences"] = {"recordings": len(train), "found": count(words_of, known)}

    videos = useful(read_texts())
    names = sorted({row["original_audio_id"] for row in videos})
    chosen = np.random.default_rng(SEED).choice(len(names), CHOICE_VIDEOS, replace=False)
    held = {names[place] for place in chosen}
    choice = [row for row in videos if row["original_audio_id"] in held]
    rest = [row for row in videos if row["original_audio_id"] not in held]
    result["videos"] = {
        "recordings": len(rest),
        "found": count([row["words"] for row in rest], known),
        "choice": len(choice),
        "found in choice": count([row["words"] for row in choice], known),
    }
    twice = {row["words"] for row in choice if len(row["words"].split()) >= TWICE_WORDS}
    twice |= {
        text
        for row in select
        if len((text := normalize(row["text"], Language.POLISH)).split()) >= TWICE_WORDS
    }
    kept = [
        row
        for row in rest
        if row["words"] not in twice
        and not any(reasons(row["words"], sequences, whole) for sequences, whole in polish)
    ]
    again = count([row["words"] for row in kept], known)
    result["videos after the rules"] = {
        "recordings": len(kept),
        "hours": round(sum(row["duration"] for row in kept) / 3600, 2),
        "one_to_three_words": sum(len(row["words"].split()) <= 3 for row in kept),
        "in choice as well": sum(row["words"] in twice for row in rest),
        "found": again,
    }

    english = sentences_data.read(
        (FLEURS_REPO_ID, FLEURS_REVISION),
        "parquet-data/en_us/train-00000-of-00001.parquet",
        ["raw_transcription"],
    )
    texts = [normalize(row["raw_transcription"], Language.ENGLISH) for row in english]
    result["English of FLEURS"] = {
        "recordings": len(texts),
        "found": count(texts, {"English": known["English"]}),
    }
    small = sentences_data.read(
        sentences_data.COMMANDS,
        "pl-PL/train_115-00000-of-00001.parquet",
        ["utt", "speaker_id"],
    )
    spoken = [normalize(row["utt"], Language.POLISH) for row in small]
    result["115 commands for the labels"] = {
        "same speakers as the evaluation": len(
            {str(row["speaker_id"]) for row in small} & sets["commands"][2]
        ),
        "speakers": len({row["speaker_id"] for row in small}),
        "found": count(spoken, {"commands": known["commands"]}),
    }
    print("RESULT", json.dumps(result, ensure_ascii=False))
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if len(sys.argv) > 3:
        both = [{"set": "train"} | row for row in kept]
        both += [{"set": "select"} | row for row in choice]
        lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in both)
        Path(sys.argv[3]).write_text("".join(lines), encoding="utf-8")
    return 0


def _sequences(texts: Iterable[str]) -> set[tuple[str, ...]]:
    """Of texts that are normalised already, in any language."""
    found = set()
    for text in texts:
        words = text.split()
        found.update(
            tuple(words[i : i + SHARED_WORDS]) for i in range(len(words) - SHARED_WORDS + 1)
        )
    return found


if __name__ == "__main__":
    sys.exit(main())
