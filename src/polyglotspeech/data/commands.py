"""Polish commands to a voice assistant: Speech-MASSIVE, spoken by 105 people.

CC BY-NC-SA 4.0, so it is used to evaluate and never to train. Every recording has its text, its
speaker and the marked entities ("jutro" is a date). Only the validation split is read.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from polyglotspeech.pipeline.audio import AudioLimits, read_recording

COMMANDS_REPO_ID = "FBK-MT/Speech-MASSIVE"
COMMANDS_REVISION = "ff792febc16187a21e5bca38fb02a55daf91dc05"
_FILES = tuple(f"pl-PL/validation-0000{part}-of-00002.parquet" for part in range(2))
_COLUMNS = ["audio", "utt", "annot_utt", "speaker_id", "is_validated"]


@dataclass(frozen=True, slots=True)
class Command:
    raw_transcription: str
    marked: str  # the text with entities as in "obudź mnie [date : jutro]"
    speaker_id: str
    row_index: int
    audio: npt.NDArray[np.float32] = field(repr=False)


def download_commands(parts: Sequence[int] = (0, 1)) -> list[Path]:
    """The files of the validation split, 350 MB each."""
    from huggingface_hub import hf_hub_download

    return [
        Path(
            hf_hub_download(
                COMMANDS_REPO_ID, _FILES[part], repo_type="dataset", revision=COMMANDS_REVISION
            )
        )
        for part in parts
    ]


def iter_commands(path: Path) -> Iterator[Command]:
    """Recordings of a file whose text was confirmed by listening."""
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(32, columns=_COLUMNS):
        for row in batch.to_pylist():
            if row["is_validated"]:
                audio = read_recording(row["audio"]["bytes"], AudioLimits(max_seconds=60))
                yield Command(row["utt"], row["annot_utt"], row["speaker_id"], index, audio)
            index += 1
