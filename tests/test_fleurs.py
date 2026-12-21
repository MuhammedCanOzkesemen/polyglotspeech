from __future__ import annotations

import errno
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from polyglotspeech.data import fleurs
from polyglotspeech.data.fleurs import (
    FLEURS_REVISION,
    FleursFormatError,
    FleursSplit,
    Split,
    compute_split_stats,
    decode_audio,
    download_split,
    iter_samples,
    parquet_filename,
)
from polyglotspeech.languages import Language
from tests.conftest import FleursParquetFactory, encode_wav


@pytest.mark.parametrize(
    ("language", "split", "expected"),
    [
        (Language.POLISH, Split.TEST, "parquet-data/pl_pl/test-00000-of-00001.parquet"),
        (Language.ENGLISH, Split.TRAIN, "parquet-data/en_us/train-00000-of-00001.parquet"),
        (
            Language.TURKISH,
            Split.VALIDATION,
            "parquet-data/tr_tr/validation-00000-of-00001.parquet",
        ),
    ],
)
def test_parquet_filename(language: Language, split: Split, expected: str) -> None:
    assert parquet_filename(language, split) == expected


def test_revision_is_a_full_commit_hash() -> None:
    assert len(FLEURS_REVISION) == 40
    int(FLEURS_REVISION, 16)  # raises if not hexadecimal


def test_download_split_pins_repository_and_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(tmp_path / "file.parquet")

    monkeypatch.setattr(fleurs, "hf_hub_download", fake_download)

    result = download_split(Language.POLISH, Split.VALIDATION, cache_dir=tmp_path)

    assert result == tmp_path / "file.parquet"
    assert calls == [
        {
            "repo_id": "google/fleurs",
            "filename": "parquet-data/pl_pl/validation-00000-of-00001.parquet",
            "repo_type": "dataset",
            "revision": FLEURS_REVISION,
            "cache_dir": tmp_path,
        }
    ]


def test_iter_samples_decodes_all_rows(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0, 2.0, 0.5))

    samples = list(iter_samples(path, Language.POLISH))

    assert [s.sample_id for s in samples] == [1000, 1001, 1002]
    assert [s.duration_seconds for s in samples] == pytest.approx([1.0, 2.0, 0.5])
    first = samples[0]
    assert first.language is Language.POLISH
    assert first.sample_rate == 16_000
    assert first.audio.dtype == np.float32
    assert first.audio.ndim == 1
    assert float(np.abs(first.audio).max()) <= 1.0
    assert first.transcription == "sentence number 0"
    assert first.raw_transcription == "Sentence number 0."


def test_row_index_is_unique_when_sentence_ids_repeat(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    # FLEURS has several speakers per sentence, so ids repeat within a split.
    path = make_fleurs_parquet(
        durations=(1.0, 1.0, 1.0, 1.0),
        row_overrides={1: {"id": 1000}, 3: {"id": 1000}},
    )

    samples = list(iter_samples(path, Language.POLISH, batch_size=3))

    assert [s.sample_id for s in samples] == [1000, 1000, 1002, 1000]
    assert [s.row_index for s in samples] == [0, 1, 2, 3]


@pytest.mark.parametrize(("limit", "expected"), [(1, 1), (2, 2), (10, 3)])
def test_iter_samples_respects_limit(
    make_fleurs_parquet: FleursParquetFactory, limit: int, expected: int
) -> None:
    path = make_fleurs_parquet(durations=(1.0, 1.0, 1.0))
    assert len(list(iter_samples(path, Language.ENGLISH, limit=limit, batch_size=1))) == expected


@pytest.mark.parametrize("kwargs", [{"limit": 0}, {"limit": -1}, {"batch_size": 0}])
def test_iter_samples_rejects_invalid_arguments(
    make_fleurs_parquet: FleursParquetFactory, kwargs: dict[str, int]
) -> None:
    path = make_fleurs_parquet()
    with pytest.raises(ValueError, match="positive"):
        list(iter_samples(path, Language.POLISH, **kwargs))


def test_iter_samples_downmixes_stereo_to_mono(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0,), channels=2)
    (sample,) = iter_samples(path, Language.TURKISH)
    assert sample.audio.ndim == 1
    assert sample.duration_seconds == pytest.approx(1.0)


def test_iter_samples_rejects_wrong_sample_rate(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0,), sample_rate=8_000)
    with pytest.raises(FleursFormatError, match="8000 Hz"):
        list(iter_samples(path, Language.POLISH))


def test_iter_samples_rejects_missing_columns(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(drop_columns=("raw_transcription",))
    with pytest.raises(FleursFormatError, match="missing columns: raw_transcription"):
        list(iter_samples(path, Language.POLISH))


def test_iter_samples_rejects_rows_without_audio_bytes(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    path = make_fleurs_parquet(durations=(1.0,), audio_bytes=[None])
    with pytest.raises(FleursFormatError, match="no embedded audio bytes"):
        list(iter_samples(path, Language.POLISH))


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not audio at all",
        b"RIFF\x00\x00\x00\x00WAVEfmt ",  # truncated WAV header
        b"\x00" * 1024,
    ],
)
def test_decode_audio_rejects_corrupt_bytes(payload: bytes) -> None:
    with pytest.raises(FleursFormatError):
        decode_audio(payload)


def test_decode_audio_rejects_empty_audio() -> None:
    with pytest.raises(FleursFormatError, match="no samples"):
        decode_audio(encode_wav(0.0))


def test_compute_split_stats(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0, 2.0, 3.0))

    stats = compute_split_stats(path)

    assert stats.num_utterances == 3
    assert stats.total_hours == pytest.approx(6.0 / 3600)
    assert stats.mean_seconds == pytest.approx(2.0)
    assert stats.min_seconds == pytest.approx(1.0)
    assert stats.max_seconds == pytest.approx(3.0)


def test_compute_split_stats_rejects_empty_file(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    path = make_fleurs_parquet(durations=())
    with pytest.raises(FleursFormatError, match="no utterances"):
        compute_split_stats(path)


@pytest.mark.parametrize("column", ["transcription", "raw_transcription"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_iter_samples_rejects_missing_transcripts(
    make_fleurs_parquet: FleursParquetFactory, column: str, value: str | None
) -> None:
    # Regression: str(None) used to turn a null transcript into the word "None".
    path = make_fleurs_parquet(durations=(1.0,), row_overrides={0: {column: value}})
    with pytest.raises(FleursFormatError, match=f"empty {column}"):
        list(iter_samples(path, Language.POLISH))


@pytest.mark.parametrize("value", [None, 0, -1])
def test_iter_samples_rejects_invalid_num_samples(
    make_fleurs_parquet: FleursParquetFactory, value: int | None
) -> None:
    path = make_fleurs_parquet(durations=(1.0,), row_overrides={0: {"num_samples": value}})
    with pytest.raises(FleursFormatError, match="invalid num_samples"):
        list(iter_samples(path, Language.POLISH))


def test_iter_samples_rejects_audio_length_mismatch(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    # The stored count drives split statistics, so it must match the decoded audio.
    path = make_fleurs_parquet(durations=(1.0,), row_overrides={0: {"num_samples": 16_001}})
    with pytest.raises(FleursFormatError, match="16000 decoded samples but num_samples is 16001"):
        list(iter_samples(path, Language.POLISH))


def test_iter_samples_rejects_null_id(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0,), row_overrides={0: {"id": None}})
    with pytest.raises(FleursFormatError, match="null id"):
        list(iter_samples(path, Language.POLISH))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({1: {"num_samples": None}}, "1 null num_samples"),
        ({0: {"num_samples": 0}, 2: {"num_samples": -5}}, "2 non-positive num_samples"),
    ],
)
def test_compute_split_stats_rejects_invalid_num_samples(
    make_fleurs_parquet: FleursParquetFactory,
    overrides: dict[int, dict[str, int | None]],
    message: str,
) -> None:
    # Regression: a null count was cast to a huge negative number of hours.
    path = make_fleurs_parquet(durations=(1.0, 2.0, 3.0), row_overrides=overrides)
    with pytest.raises(FleursFormatError, match=message):
        compute_split_stats(path)


def _corrupt_middle(path: Path) -> None:
    """Overwrite bytes in the middle of the file, leaving header and footer intact."""
    data = bytearray(path.read_bytes())
    start = len(data) // 3
    data[start : start + len(data) // 3] = b"\x00" * (len(data) // 3)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.write_bytes(b"this is not a parquet file"),
        lambda path: path.write_bytes(path.read_bytes()[: path.stat().st_size // 2]),
    ],
    ids=["garbage", "truncated"],
)
def test_unopenable_parquet_raises_format_error(
    make_fleurs_parquet: FleursParquetFactory, damage: Any
) -> None:
    # Regression: PyArrow's ArrowInvalid used to escape unhandled when opening the file.
    path = make_fleurs_parquet(durations=(1.0,) * 8)
    damage(path)
    with pytest.raises(FleursFormatError, match="not a readable Parquet file"):
        list(iter_samples(path, Language.POLISH))
    with pytest.raises(FleursFormatError, match="not a readable Parquet file"):
        compute_split_stats(path)


def test_corrupt_page_raises_format_error_while_streaming(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    # Regression: a damaged data page raised a plain OSError midway through iteration.
    # compute_split_stats is not checked here: it reads only num_samples, which this
    # damage leaves intact, so succeeding is correct.
    path = make_fleurs_parquet(durations=(1.0,) * 8)
    _corrupt_middle(path)
    with pytest.raises(FleursFormatError):
        list(iter_samples(path, Language.POLISH, batch_size=1))


def test_missing_file_is_not_reported_as_corrupt(tmp_path: Path) -> None:
    # FileNotFoundError is an OSError, but it must not be disguised as a format error.
    missing = tmp_path / "missing.parquet"
    with pytest.raises(FileNotFoundError):
        list(iter_samples(missing, Language.POLISH))
    with pytest.raises(FileNotFoundError):
        compute_split_stats(missing)


def test_iter_samples_stops_reading_once_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch, make_fleurs_parquet: FleursParquetFactory
) -> None:
    # Regression: reaching the limit at the end of a batch still read the next batch.
    path = make_fleurs_parquet(durations=(1.0,) * 6)
    batches_read = 0
    real_parquet_file = pq.ParquetFile

    def counting_parquet_file(*args: Any, **kwargs: Any) -> Any:
        parquet_file = real_parquet_file(*args, **kwargs)
        real_iter_batches = parquet_file.iter_batches

        def iter_batches(*batch_args: Any, **batch_kwargs: Any) -> Iterator[Any]:
            nonlocal batches_read
            for batch in real_iter_batches(*batch_args, **batch_kwargs):
                batches_read += 1
                yield batch

        parquet_file.iter_batches = iter_batches
        return parquet_file

    monkeypatch.setattr(pq, "ParquetFile", counting_parquet_file)

    samples = list(iter_samples(path, Language.POLISH, limit=2, batch_size=2))

    assert len(samples) == 2
    assert batches_read == 1


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "Permission denied"),
        IsADirectoryError(errno.EISDIR, "Is a directory"),
        OSError(errno.EIO, "Input/output error"),
    ],
    ids=["permission", "is-directory", "disk-io"],
)
@pytest.mark.parametrize("stage", ["open", "read"])
def test_system_errors_are_not_reported_as_corrupt_data(
    monkeypatch: pytest.MonkeyPatch,
    make_fleurs_parquet: FleursParquetFactory,
    error: OSError,
    stage: str,
) -> None:
    # Regression: any OSError, including PermissionError, was reported as a corrupt file.
    path = make_fleurs_parquet()
    real_parquet_file = pq.ParquetFile

    def failing_parquet_file(*args: Any, **kwargs: Any) -> Any:
        if stage == "open":
            raise error
        parquet_file = real_parquet_file(*args, **kwargs)

        def failing_read(*read_args: Any, **read_kwargs: Any) -> Any:
            raise error

        parquet_file.iter_batches = failing_read
        parquet_file.read = failing_read
        return parquet_file

    monkeypatch.setattr(pq, "ParquetFile", failing_parquet_file)

    with pytest.raises(type(error)) as raised:
        list(iter_samples(path, Language.POLISH))
    assert raised.value is error
    with pytest.raises(type(error)) as raised:
        compute_split_stats(path)
    assert raised.value is error


def test_errors_thrown_into_the_generator_are_not_masked(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    # An error raised by the caller at the yield point must surface unchanged.
    samples = iter_samples(make_fleurs_parquet(), Language.POLISH)
    assert isinstance(samples, Generator)
    next(samples)
    caller_error = OSError("raised by the caller")
    with pytest.raises(OSError, match="raised by the caller") as raised:
        samples.throw(caller_error)
    assert raised.value is caller_error


def test_split_gives_random_access_matching_streaming(
    make_fleurs_parquet: FleursParquetFactory,
) -> None:
    path = make_fleurs_parquet(durations=(1.0, 2.0, 0.5), row_overrides={2: {"id": 1000}})

    split = FleursSplit(path, Language.TURKISH)
    streamed = list(iter_samples(path, Language.TURKISH))

    assert len(split) == 3
    for index in (2, 0, 1):  # any order
        sample = split[index]
        assert sample.row_index == index
        assert sample.sample_id == streamed[index].sample_id
        assert sample.raw_transcription == streamed[index].raw_transcription
        np.testing.assert_array_equal(sample.audio, streamed[index].audio)
    assert [s.row_index for s in split[1:]] == [1, 2]


def test_split_respects_limit_and_bounds(make_fleurs_parquet: FleursParquetFactory) -> None:
    split = FleursSplit(make_fleurs_parquet(durations=(1.0, 1.0, 1.0)), Language.POLISH, limit=2)

    assert len(split) == 2
    with pytest.raises(IndexError):
        split[2]
    with pytest.raises(IndexError):
        split[-1]
    with pytest.raises(ValueError, match="positive"):
        FleursSplit(make_fleurs_parquet(name="other.parquet"), Language.POLISH, limit=0)


def test_split_validates_rows_on_access(make_fleurs_parquet: FleursParquetFactory) -> None:
    path = make_fleurs_parquet(durations=(1.0, 1.0), row_overrides={1: {"raw_transcription": " "}})
    split = FleursSplit(path, Language.POLISH)

    assert split[0].row_index == 0
    with pytest.raises(FleursFormatError, match="raw_transcription"):
        split[1]


def test_split_rejects_unreadable_and_incomplete_files(
    make_fleurs_parquet: FleursParquetFactory, tmp_path: Path
) -> None:
    garbage = tmp_path / "garbage.parquet"
    garbage.write_bytes(b"not parquet")
    with pytest.raises(FleursFormatError, match="not a readable Parquet file"):
        FleursSplit(garbage, Language.POLISH)
    with pytest.raises(FleursFormatError, match="missing columns: audio"):
        FleursSplit(make_fleurs_parquet(drop_columns=("audio",)), Language.POLISH)
