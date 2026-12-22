"""Read the Polish development split of Multilingual LibriSpeech (MLS).

MLS (Pratap et al., 2020; CC BY 4.0) consists of LibriVox audiobooks. It serves as an
out-of-domain check: other speakers, recording conditions and texts than FLEURS. Only the
development split can be read here. The MLS test split is deliberately not reachable.

Three properties of the split shape its use:

* 512 segments come from only 4 speakers with one chapter each, so results do not generalise
  to new speakers, and neighbouring segments share speaker, text and recording conditions.
* Transcripts are lower case without punctuation, and numbers are spelled out. Whisper writes
  digits, so the absolute WER is too high; a comparison of two systems is affected equally only
  if both write numbers the same way.
* Segments are cut at pauses, not at sentence boundaries.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from polyglotspeech.data.fleurs import FleursFormatError, decode_audio, parquet_errors

MLS_REPO_ID = "facebook/multilingual_librispeech"
MLS_REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
MLS_SAMPLE_RATE = 16_000
_DEV_FILE = "polish/dev-00000-of-00001.parquet"
# Consecutive segments treated as one dependent group: about 2.5 minutes of reading.
BLOCK_SEGMENTS = 10

_KEY_COLUMNS = ("speaker_id", "chapter_id", "begin_time")
_REQUIRED_COLUMNS = (*_KEY_COLUMNS, "audio", "transcript")


@dataclass(frozen=True, slots=True)
class MlsSample:
    """One MLS segment, with the fields evaluation needs.

    ``sample_id`` numbers the block of consecutive segments it belongs to (the group that the
    bootstrap resamples); ``row_index`` identifies the segment within the pinned file;
    ``position`` is its place in the reading order of its speaker, counted from 0.
    """

    sample_id: int
    row_index: int
    speaker_id: str
    audio: npt.NDArray[np.float32]
    raw_transcription: str
    position: int

    @property
    def duration_seconds(self) -> float:
        """Duration of the audio in seconds."""
        return len(self.audio) / MLS_SAMPLE_RATE


def download_mls_dev() -> Path:
    """Download the Polish development split (33 MB) at the pinned revision."""
    return Path(
        hf_hub_download(
            repo_id=MLS_REPO_ID, filename=_DEV_FILE, repo_type="dataset", revision=MLS_REVISION
        )
    )


def reading_order(rows: Sequence[dict[str, Any]]) -> list[tuple[int, int]]:
    """Block number and position within the speaker's reading order of every row.

    The file is not in reading order, so segments are ordered by their start time. Each speaker
    reads a single chapter in this split. A second one would make positions ambiguous, so it is
    refused.
    """
    speakers: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        speakers[row["speaker_id"]].append(index)
    result = [(0, 0)] * len(rows)
    next_block = 0
    for speaker in sorted(speakers):
        members = speakers[speaker]
        if len({rows[i]["chapter_id"] for i in members}) != 1:
            raise FleursFormatError(f"MLS speaker {speaker} has more than one chapter")
        ordered = sorted(members, key=lambda i: float(rows[i]["begin_time"]))
        for position, index in enumerate(ordered):
            result[index] = (next_block + position // BLOCK_SEGMENTS, position)
        next_block += (len(ordered) - 1) // BLOCK_SEGMENTS + 1
    return result


def iter_mls_samples(
    parquet_path: Path, limit: int | None = None, batch_size: int = 32
) -> Iterator[MlsSample]:
    """Yield decoded segments in file order.

    Raises:
        ValueError: If ``limit`` is not positive.
        FleursFormatError: If the file or a segment has an unexpected format.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer or None")
    with parquet_errors(parquet_path):
        parquet_file = pq.ParquetFile(parquet_path)
        missing = set(_REQUIRED_COLUMNS) - set(parquet_file.schema_arrow.names)
        if missing:
            raise FleursFormatError(
                f"{parquet_path.name} is missing columns: {', '.join(sorted(missing))}"
            )
        order = reading_order(parquet_file.read(columns=list(_KEY_COLUMNS)).to_pylist())
    batches = parquet_file.iter_batches(batch_size=batch_size, columns=list(_REQUIRED_COLUMNS))
    row_index = 0
    while True:
        with parquet_errors(parquet_path):
            batch = next(batches, None)
        if batch is None:
            return
        for row in batch.to_pylist():
            if limit is not None and row_index >= limit:
                return
            yield _to_sample(row, row_index, *order[row_index])
            row_index += 1


def _to_sample(row: dict[str, Any], row_index: int, block: int, position: int) -> MlsSample:
    transcript = row["transcript"]
    if not isinstance(transcript, str) or not transcript.strip():
        raise FleursFormatError(f"MLS row {row_index} has an empty transcript")
    audio, sample_rate = decode_audio(row["audio"]["bytes"])
    if sample_rate != MLS_SAMPLE_RATE:
        raise FleursFormatError(
            f"MLS row {row_index} has sample rate {sample_rate} Hz, expected {MLS_SAMPLE_RATE} Hz"
        )
    return MlsSample(
        sample_id=block,
        row_index=row_index,
        speaker_id=row["speaker_id"],
        audio=audio,
        raw_transcription=transcript,
        position=position,
    )
