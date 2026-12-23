"""Download and read the FLEURS speech dataset.

FLEURS is read directly from its Parquet files on the Hugging Face Hub, pinned to a fixed
revision. No dataset loading scripts are executed, so no remote code runs on this machine.

Audio is decoded in memory and never written to disk by this module. Transcripts and audio
are never logged; only counts and durations are.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, overload

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from polyglotspeech.languages import Language, get_spec

logger = logging.getLogger(__name__)

FLEURS_REPO_ID = "google/fleurs"
# Pinned dataset revision. Changing it invalidates every stored evaluation result.
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_SAMPLE_RATE = 16_000

_REQUIRED_COLUMNS = ("id", "num_samples", "audio", "transcription", "raw_transcription")


class Split(StrEnum):
    """Dataset splits. ``TEST`` is reserved for final evaluation only."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class FleursFormatError(ValueError):
    """Raised when a FLEURS file or sample does not have the expected format."""


@dataclass(frozen=True, slots=True)
class FleursSample:
    """One utterance from FLEURS.

    Attributes:
        sample_id: FLEURS sentence id. Several speakers may record the same sentence,
            so this id is not unique within a split.
        row_index: Position of the row in the split's Parquet file, counted from 0.
            Unique within a split and stable for a pinned dataset revision; use it, not
            ``sample_id``, to pair the same utterance across runs.
        language: Language of the utterance.
        audio: Mono waveform as float32 in the range [-1, 1].
        sample_rate: Sampling rate of ``audio`` in Hz.
        transcription: FLEURS-normalised transcription (lower case, no punctuation).
        raw_transcription: Original transcription with casing and punctuation.
    """

    sample_id: int
    row_index: int
    language: Language
    audio: npt.NDArray[np.float32]
    sample_rate: int
    transcription: str
    raw_transcription: str

    @property
    def duration_seconds(self) -> float:
        """Duration of the audio in seconds."""
        return len(self.audio) / self.sample_rate

    @property
    def speaker_id(self) -> None:
        """Always None: FLEURS publishes no speaker ids."""
        return None

    @property
    def position(self) -> None:
        """Always None: FLEURS sentences have no reading order."""
        return None


@dataclass(frozen=True, slots=True)
class SplitStats:
    """Summary of one FLEURS split, computed without decoding audio."""

    num_utterances: int
    total_hours: float
    mean_seconds: float
    min_seconds: float
    max_seconds: float


def parquet_filename(language: Language, split: Split) -> str:
    """Return the repository path of the Parquet file for a language and split."""
    config = get_spec(language).fleurs_config
    return f"parquet-data/{config}/{split.value}-00000-of-00001.parquet"


def download_split(language: Language, split: Split, cache_dir: Path | None = None) -> Path:
    """Download one FLEURS split at the pinned revision and return its local path.

    Files are cached by ``huggingface_hub``; repeated calls do not download again.
    """
    filename = parquet_filename(language, split)
    logger.info(
        "Fetching FLEURS %s/%s at revision %s", language.value, split.value, FLEURS_REVISION
    )
    local_path = hf_hub_download(
        repo_id=FLEURS_REPO_ID,
        filename=filename,
        repo_type="dataset",
        revision=FLEURS_REVISION,
        cache_dir=cache_dir,
    )
    return Path(local_path)


@contextmanager
def parquet_errors(parquet_path: Path) -> Iterator[None]:
    """Translate PyArrow data-corruption failures into :class:`FleursFormatError`.

    A damaged file can fail when it is opened (``ArrowInvalid``) or later, while a damaged
    page is read: PyArrow then raises a *plain* ``OSError`` without an ``errno``.

    Operating-system failures are a different problem from corrupt data and propagate
    unchanged: ``OSError`` subclasses such as ``FileNotFoundError`` or ``PermissionError``,
    and any ``OSError`` carrying an ``errno`` (for example a disk I/O error).
    """
    try:
        yield
    except pa.ArrowException as error:
        raise FleursFormatError(f"{parquet_path.name} is not a readable Parquet file") from error
    except OSError as error:
        if type(error) is not OSError or error.errno is not None:
            raise
        raise FleursFormatError(f"{parquet_path.name} is not a readable Parquet file") from error


def _open_parquet(parquet_path: Path) -> Any:
    """Open a Parquet file and check that it has the columns this module needs."""
    with parquet_errors(parquet_path):
        parquet_file = pq.ParquetFile(parquet_path)
    columns = set(parquet_file.schema_arrow.names)
    missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise FleursFormatError(f"{parquet_path.name} is missing columns: {', '.join(missing)}")
    return parquet_file


def decode_audio(audio_bytes: bytes) -> tuple[npt.NDArray[np.float32], int]:
    """Decode an encoded audio file held in memory into a mono float32 waveform.

    Returns:
        The waveform and its sampling rate in Hz.

    Raises:
        FleursFormatError: If the bytes cannot be decoded as audio or contain no samples.
    """
    try:
        data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError) as error:
        raise FleursFormatError("Audio bytes could not be decoded") from error
    if data.shape[0] == 0:
        raise FleursFormatError("Decoded audio contains no samples")
    mono: npt.NDArray[np.float32] = data.mean(axis=1, dtype=np.float32)
    return mono, int(sample_rate)


def _require_text(row: dict[str, Any], column: str) -> str:
    """Return a non-empty string column value, rejecting nulls and blank strings."""
    value = row[column]
    if not isinstance(value, str) or not value.strip():
        raise FleursFormatError(f"Sample {row['id']} has an empty {column}")
    return value


def _to_sample(row: dict[str, Any], row_index: int, language: Language) -> FleursSample:
    sample_id = row["id"]
    if not isinstance(sample_id, int):
        raise FleursFormatError("Found a sample with a null id")
    num_samples = row["num_samples"]
    if not isinstance(num_samples, int) or num_samples <= 0:
        raise FleursFormatError(f"Sample {sample_id} has invalid num_samples: {num_samples!r}")

    audio_field = row["audio"]
    if not isinstance(audio_field, dict) or not isinstance(audio_field.get("bytes"), bytes):
        raise FleursFormatError(f"Sample {sample_id} has no embedded audio bytes")
    audio, sample_rate = decode_audio(audio_field["bytes"])
    if sample_rate != FLEURS_SAMPLE_RATE:
        raise FleursFormatError(
            f"Sample {sample_id} has sample rate {sample_rate} Hz, expected {FLEURS_SAMPLE_RATE} Hz"
        )
    # compute_split_stats trusts num_samples without decoding, so keep the two consistent.
    if len(audio) != num_samples:
        raise FleursFormatError(
            f"Sample {sample_id} has {len(audio)} decoded samples but num_samples is {num_samples}"
        )
    return FleursSample(
        sample_id=sample_id,
        row_index=row_index,
        language=language,
        audio=audio,
        sample_rate=sample_rate,
        transcription=_require_text(row, "transcription"),
        raw_transcription=_require_text(row, "raw_transcription"),
    )


def iter_samples(
    parquet_path: Path,
    language: Language,
    limit: int | None = None,
    batch_size: int = 32,
) -> Iterator[FleursSample]:
    """Yield decoded samples from a FLEURS Parquet file, streaming in small batches.

    Args:
        parquet_path: Local path of a FLEURS Parquet file.
        language: Language of the file.
        limit: Maximum number of samples to yield; ``None`` yields all of them.
        batch_size: Number of rows read from disk at a time; bounds memory use.

    Raises:
        ValueError: If ``limit`` or ``batch_size`` is not positive.
        FleursFormatError: If the file or a sample has an unexpected format.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer or None")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    parquet_file = _open_parquet(parquet_path)
    batches = parquet_file.iter_batches(batch_size=batch_size, columns=list(_REQUIRED_COLUMNS))
    yielded = 0
    while True:
        # Only the read is guarded: errors raised by the caller at ``yield`` must pass through.
        with parquet_errors(parquet_path):
            batch = next(batches, None)
        if batch is None:
            return
        for row in batch.to_pylist():
            # Reading starts at the first row, so the count so far is the row's index.
            yield _to_sample(row, yielded, language)
            yielded += 1
            if limit is not None and yielded >= limit:
                return  # stop before reading another batch


def compute_split_stats(parquet_path: Path) -> SplitStats:
    """Summarise a FLEURS split using the stored sample counts, without decoding audio.

    The counts are checked to be present and positive. Whether they match the audio is
    checked by :func:`iter_samples`, which decodes it.
    """
    parquet_file = _open_parquet(parquet_path)
    with parquet_errors(parquet_path):
        column = parquet_file.read(columns=["num_samples"]).column("num_samples")
    if column.null_count:
        raise FleursFormatError(f"{parquet_path.name} has {column.null_count} null num_samples")
    counts = np.asarray(column.to_numpy(), dtype=np.int64)
    if counts.size == 0:
        raise FleursFormatError(f"{parquet_path.name} contains no utterances")
    non_positive = int((counts <= 0).sum())
    if non_positive:
        raise FleursFormatError(f"{parquet_path.name} has {non_positive} non-positive num_samples")
    seconds = counts / FLEURS_SAMPLE_RATE
    return SplitStats(
        num_utterances=int(counts.size),
        total_hours=float(seconds.sum() / 3600),
        mean_seconds=float(seconds.mean()),
        min_seconds=float(seconds.min()),
        max_seconds=float(seconds.max()),
    )


class FleursSplit(Sequence[FleursSample]):
    """Random access to the utterances of a FLEURS Parquet file, for training.

    The text and encoded audio columns are held in memory (about 2 GB for the Polish
    training split); audio is decoded only when an utterance is accessed, with the same
    validation as :func:`iter_samples`. ``row_index`` equals the position in the file.
    """

    def __init__(self, parquet_path: Path, language: Language, limit: int | None = None) -> None:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer or None")
        parquet_file = _open_parquet(parquet_path)
        with parquet_errors(parquet_path):
            table = parquet_file.read(columns=list(_REQUIRED_COLUMNS))
        self._table = table if limit is None else table.slice(0, limit)
        self._language = language

    def __len__(self) -> int:
        return int(self._table.num_rows)

    @overload
    def __getitem__(self, index: int) -> FleursSample: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[FleursSample]: ...

    def __getitem__(self, index: int | slice) -> FleursSample | Sequence[FleursSample]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if not 0 <= index < len(self):
            raise IndexError(f"Row {index} is out of range for {len(self)} rows")
        row = self._table.slice(index, 1).to_pylist()[0]
        return _to_sample(row, index, self._language)
