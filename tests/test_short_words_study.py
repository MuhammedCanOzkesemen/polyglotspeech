"""The parts of the study that need no model: the word in its room, and less of that room."""

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from polyglotspeech.pipeline.speech import Piece

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = pytest.importorskip("short_words_study")
    assert isinstance(module, ModuleType)
    return module


def test_nobody_speaks_in_both_halves(study: ModuleType) -> None:
    rows = study.manifest(SCRIPTS / "short_words.tsv")
    first, second = (
        {row["speaker"] for row in rows if row["half"] == half} for half in ("cause", "confirm")
    )
    assert len(first) == 26
    assert len(second) == 25
    assert not first & second
    assert len({row["sha1"] for row in rows}) == len(rows)
    assert {row["licence"] for row in rows} == {"CC0", "CC BY 4.0", "CC BY-SA 4.0"}


def test_the_quiet_edges_are_removed(study: ModuleType) -> None:
    audio = np.zeros(study.RATE, dtype=np.float32)
    audio[4000:8000] = 0.5
    assert study.spoken_part(audio).size == 4000 - 1 + 2 * (study.RATE // 50)


def test_less_room_and_the_same_word(study: ModuleType) -> None:
    rate = study.RATE
    rng = np.random.default_rng(1)
    room = rng.normal(0, 0.01, 2 * rate).astype(np.float32)
    word = np.zeros_like(room)
    word[rate : rate + 8000] = 0.2 * np.sin(np.arange(8000) * 0.3)
    clean = study.cleaner(room + word, [Piece(rate - 1000, rate + 9000)])
    assert clean.size == room.size
    assert np.std(clean[2000:12000]) < 0.5 * np.std(room)
    assert abs(np.std(clean[rate : rate + 8000]) / np.std(word[rate : rate + 8000]) - 1) < 0.1
