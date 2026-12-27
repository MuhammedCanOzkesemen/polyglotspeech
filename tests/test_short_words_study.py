"""The parts of the study that need no model: the word in its room, and less of that room."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from short_words_study import RATE, cleaner, manifest, spoken_part  # type: ignore[import-not-found]

from polyglotspeech.pipeline.speech import Piece

WORDS = Path(__file__).parents[1] / "scripts" / "short_words.tsv"


def test_nobody_speaks_in_both_halves() -> None:
    rows = manifest(WORDS)
    first, second = (
        {row["speaker"] for row in rows if row["half"] == half} for half in ("cause", "confirm")
    )
    assert len(first) == 26
    assert len(second) == 25
    assert not first & second
    assert len({row["sha1"] for row in rows}) == len(rows)
    assert {row["licence"] for row in rows} == {"CC0", "CC BY 4.0", "CC BY-SA 4.0"}


def test_the_quiet_edges_are_removed() -> None:
    audio = np.zeros(RATE, dtype=np.float32)
    audio[4000:8000] = 0.5
    assert spoken_part(audio).size == 4000 - 1 + 2 * (RATE // 50)


def test_less_room_and_the_same_word() -> None:
    rng = np.random.default_rng(1)
    room = rng.normal(0, 0.01, 2 * RATE).astype(np.float32)
    word = np.zeros_like(room)
    word[RATE : RATE + 8000] = 0.2 * np.sin(np.arange(8000) * 0.3)
    clean = cleaner(room + word, [Piece(RATE - 1000, RATE + 9000)])
    assert clean.size == room.size
    assert np.std(clean[2000:12000]) < 0.5 * np.std(room)
    assert abs(np.std(clean[RATE : RATE + 8000]) / np.std(word[RATE : RATE + 8000]) - 1) < 0.1
