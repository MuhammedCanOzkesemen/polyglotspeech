from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polyglotspeech.data import conversations
from polyglotspeech.data.conversations import (
    AMI_HEADSET,
    AMI_TABLE,
    EDACC,
    SPOKEN_WORDS,
    ConversationSample,
    ConversationSet,
    iter_conversation_samples,
    replace_words,
)
from polyglotspeech.data.fleurs import FleursFormatError
from tests.conftest import encode_wav


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _ami_row(speaker: str, start: float, seconds: float, frequency: float) -> dict[str, Any]:
    return {
        "meeting_id": "ES2011",
        "speaker_id": speaker,
        "begin_time": start,
        "end_time": start + seconds,
        "text": f"SPEAKER {speaker} AT {start:g}",
        "audio": {"bytes": encode_wav(seconds, frequency=frequency), "path": None},
    }


def _edacc_row(text: str, seconds: float = 1.5, speaker: str = "C1-A") -> dict[str, Any]:
    audio = {"bytes": encode_wav(seconds, sample_rate=32_000), "path": None}
    return {"speaker": speaker, "accent": "Scottish English", "text": text, "audio": audio}


def _read(source: ConversationSet, *paths: Path) -> list[ConversationSample]:
    return list(iter_conversation_samples(source, paths))


def test_both_microphones_give_the_same_segments_in_any_file_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversations, "SEGMENTS", 4)
    monkeypatch.setattr(conversations, "SHORT_SEGMENTS", 1)
    rows = [("A", i, 1.0 + i / 100) for i in range(9)] + [("B", 1, 1.5), ("B", 9, 0.5)]
    headset = _write(tmp_path / "ihm", [_ami_row(*row, 300) for row in rows])
    table = _write(tmp_path / "sdm", [_ami_row(*row, 900) for row in reversed(rows)])

    close, distant = _read(AMI_HEADSET, headset), _read(AMI_TABLE, table)

    def identity(samples: list[ConversationSample]) -> list[tuple[int, int, str]]:
        return [(s.row_index, s.sample_id, s.raw_transcription) for s in samples]

    assert identity(close) == identity(distant)
    assert close[0].audio.tolist() != distant[0].audio.tolist()
    # The quiet speaker is not drowned out: every speaker has a turn before anybody's second one.
    assert Counter(s.sample_id for s in close if s.duration_seconds >= 1) == {0: 3, 1: 1}
    assert [s.raw_transcription for s in close if s.duration_seconds < 1] == ["SPEAKER B AT 9"]


def test_only_segments_that_can_be_scored_are_used(tmp_path: Path) -> None:
    rows = [
        _edacc_row("WELL <LAUGH> I UM THINK SO"),
        _edacc_row("I HAVEN'T READ <OVERLAP>"),
        _edacc_row("IGNORE_TIME_SEGMENT_IN_SCORING"),
        _edacc_row("MM HMM <BREATH>"),
        _edacc_row("TOO LONG", seconds=30.5),
        _edacc_row("YES", speaker="C1-B"),
    ]
    first, second = (_write(tmp_path / name, part) for name, part in (("a", rows[:3]), ("b", rows)))

    samples = _read(EDACC, first, second)

    assert [(s.row_index, s.sample_id, s.group) for s in samples] == [
        (0, 0, "Scottish English"),
        (1, 0, "Scottish English"),
        (2, 1, "Scottish English"),
    ]
    assert samples[0].raw_transcription.split() == ["WELL", "I", "UM", "THINK", "SO"]
    assert samples[0].audio.size == 24_000  # 32 kHz became 16 kHz
    assert (samples[0].speaker_id, samples[0].position) == (None, None)


def test_hesitations_do_not_count_and_spellings_of_okay_are_equal() -> None:
    assert replace_words("uh ok i mhm see", SPOKEN_WORDS) == "okay i see"


def test_unexpected_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FleursFormatError, match="missing columns: accent, speaker"):
        _read(EDACC, _write(tmp_path / "a", [{"text": "x", "audio": {"bytes": b""}}]))
    broken = {**_edacc_row("HELLO"), "audio": {"bytes": b"no audio"}}
    with pytest.raises(FleursFormatError, match="could not be decoded"):
        _read(EDACC, _write(tmp_path / "b", [broken]))


def test_only_validation_files_are_downloaded_at_a_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[dict[str, str]] = []

    def download(**options: str) -> str:
        requested.append(options)
        return options["filename"]

    monkeypatch.setattr(conversations, "hf_hub_download", download)
    for source in (AMI_HEADSET, AMI_TABLE, EDACC):
        assert len(conversations.download_conversations(source)) == len(source.files)
    assert all("validation" in options["filename"] for options in requested)
    assert all(len(options["revision"]) == 40 for options in requested)
