from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polyglotspeech.data.commands import iter_commands
from tests.conftest import encode_wav


def test_only_confirmed_recordings_are_read(tmp_path: Path) -> None:
    rows = [
        {
            "audio": {"bytes": encode_wav(seconds), "path": "x.wav"},
            "utt": "obudź mnie jutro",
            "annot_utt": "obudź mnie [date : jutro]",
            "speaker_id": "a",
            "is_validated": confirmed,
        }
        for seconds, confirmed in ((1.0, False), (2.0, True))
    ]
    path = tmp_path / "commands.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    (command,) = iter_commands(path)
    assert (command.raw_transcription, command.speaker_id) == ("obudź mnie jutro", "a")
    assert command.marked == "obudź mnie [date : jutro]"
    assert command.row_index == 1
    assert command.audio.dtype == np.float32
    assert command.audio.size == pytest.approx(2 * 16_000)
