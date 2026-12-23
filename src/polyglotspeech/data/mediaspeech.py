"""Read a part of the Turkish MediaSpeech recordings.

MediaSpeech (Kolobov et al., 2021; OpenSLR 108; CC BY 4.0) holds short clips of media videos with
manual transcripts. For Turkish it has the role that MLS has for Polish: an out-of-domain check.
FLEURS alone would favour a model that was trained on the FLEURS train split.

* Only every third clip of the first of two files is used. The second file is never read here, so
  it stays unseen.
* Transcripts are lower case without punctuation, and numbers are spelled out.
* The source video of a clip is unknown. Clips count as independent although some share a speaker,
  so intervals are too narrow rather than too wide.
* The authors of Bitig found four clips in their training audio. Those are left out for everyone.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from polyglotspeech.data.fleurs import FleursFormatError, decode_audio, parquet_errors

MEDIASPEECH_REPO_ID = "ymoslem/MediaSpeech"
MEDIASPEECH_REVISION = "4008a968760f2187b0c5b2b2db965f1283433059"
MEDIASPEECH_SAMPLE_RATE = 16_000
_FILE = "tr/train-00000-of-00002.parquet"
_STEP = 3
_REQUIRED_COLUMNS = ("audio", "sentence")
# https://huggingface.co/turkish-sa-asr/bitig-large-v1.0, section "Evaluation"
SEEN_IN_TRAINING = frozenset(
    {
        "998a8657-04ec-4c69-9328-c4bec9ab57bb",
        "42afea1f-7828-498d-88b7-9415ed2d4d0f",
        "9d5eeb73-73fe-4e8a-b53e-718325a91de1",
        "f8e65143-55d7-4f2b-ad5f-26ed510d2485",
    }
)


@dataclass(frozen=True, slots=True)
class MediaSpeechSample:
    """One clip, with the fields evaluation needs. ``row_index`` is its place in the file."""

    row_index: int
    audio: npt.NDArray[np.float32]
    raw_transcription: str
    speaker_id: str | None = None
    position: int | None = None

    @property
    def sample_id(self) -> int:
        """The group that the bootstrap resamples: every clip is its own."""
        return self.row_index

    @property
    def duration_seconds(self) -> float:
        """Duration of the audio in seconds."""
        return len(self.audio) / MEDIASPEECH_SAMPLE_RATE


def download_mediaspeech() -> Path:
    """Download the first Turkish file (312 MB) at the pinned revision."""
    return Path(
        hf_hub_download(
            repo_id=MEDIASPEECH_REPO_ID,
            filename=_FILE,
            repo_type="dataset",
            revision=MEDIASPEECH_REVISION,
        )
    )


def iter_mediaspeech_samples(
    parquet_path: Path, limit: int | None = None
) -> Iterator[MediaSpeechSample]:
    """Yield every third clip in file order, without the clips seen in training.

    Raises:
        FleursFormatError: If the file or a clip has an unexpected format.
    """
    return islice(_samples(parquet_path), limit)


def _samples(parquet_path: Path) -> Iterator[MediaSpeechSample]:
    with parquet_errors(parquet_path):
        parquet_file = pq.ParquetFile(parquet_path)
        missing = set(_REQUIRED_COLUMNS) - set(parquet_file.schema_arrow.names)
        if missing:
            raise FleursFormatError(
                f"{parquet_path.name} is missing columns: {', '.join(sorted(missing))}"
            )
    batches = parquet_file.iter_batches(batch_size=32, columns=list(_REQUIRED_COLUMNS))
    row_index = 0
    while True:
        with parquet_errors(parquet_path):
            batch = next(batches, None)
        if batch is None:
            return
        for row in batch.to_pylist():
            if row_index % _STEP == 0 and _clip_id(row, row_index) not in SEEN_IN_TRAINING:
                yield _to_sample(row, row_index)
            row_index += 1


def _clip_id(row: dict[str, Any], row_index: int) -> str:
    path = row["audio"]["path"]
    if not path:
        raise FleursFormatError(f"MediaSpeech row {row_index} has no file name")
    return Path(path).stem


def _to_sample(row: dict[str, Any], row_index: int) -> MediaSpeechSample:
    sentence = row["sentence"]
    if not isinstance(sentence, str) or not sentence.strip():
        raise FleursFormatError(f"MediaSpeech row {row_index} has an empty transcript")
    audio, sample_rate = decode_audio(row["audio"]["bytes"])
    if sample_rate != MEDIASPEECH_SAMPLE_RATE:
        raise FleursFormatError(
            f"MediaSpeech row {row_index} has sample rate {sample_rate} Hz, "
            f"expected {MEDIASPEECH_SAMPLE_RATE} Hz"
        )
    return MediaSpeechSample(row_index, audio, sentence)
