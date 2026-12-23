from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polyglotspeech.data import mls
from polyglotspeech.data.fleurs import FleursFormatError
from tests.conftest import encode_wav

Factory = Callable[..., Path]


@pytest.fixture
def make_mls(tmp_path: Path) -> Factory:
    def factory(count: int = 3, sample_rate: int = 16_000, **overrides: Any) -> Path:
        rows = [
            {
                "audio": {"bytes": encode_wav(0.5, sample_rate), "path": f"{i}.opus"},
                "begin_time": float(100 - i),  # file order is not reading order
                "transcript": f"zdanie {i}",
                "speaker_id": "7",
                "chapter_id": "70",
                **overrides,
            }
            for i in range(count)
        ]
        path = tmp_path / "dev.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        return path

    return factory


def test_segments_are_read_in_file_order_with_their_block(make_mls: Factory) -> None:
    samples = list(mls.iter_mls_samples(make_mls(12), batch_size=5))

    assert [s.row_index for s in samples] == list(range(12))
    # Reading order is reversed: the last two rows open the chapter.
    assert [s.sample_id for s in samples] == [1, 1] + [0] * 10
    assert [s.position for s in samples] == list(range(11, -1, -1))
    assert samples[0].speaker_id == "7"
    assert samples[0].raw_transcription == "zdanie 0"
    assert samples[0].duration_seconds == pytest.approx(0.5)


def test_blocks_never_span_speakers() -> None:
    rows = [
        {"speaker_id": speaker, "chapter_id": "1", "begin_time": float(time)}
        for speaker, count in (("b", 2), ("a", 11))
        for time in range(count)
    ]
    order = mls.reading_order(rows)
    assert order[:2] == [(2, 0), (2, 1)]
    assert order[2:] == [(0, i) for i in range(10)] + [(1, 10)]


def test_a_second_chapter_of_a_speaker_is_refused() -> None:
    rows = [{"speaker_id": "a", "chapter_id": c, "begin_time": 0.0} for c in ("1", "2")]
    with pytest.raises(FleursFormatError, match="more than one chapter"):
        mls.reading_order(rows)


def test_limit(make_mls: Factory) -> None:
    path = make_mls(3)
    assert len(list(mls.iter_mls_samples(path, limit=2))) == 2
    with pytest.raises(ValueError, match="limit"):
        next(mls.iter_mls_samples(path, limit=0))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"transcript": " "}, "empty transcript"),
        ({"sample_rate": 8_000}, "sample rate 8000"),
    ],
)
def test_invalid_segments_are_rejected(
    make_mls: Factory, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(FleursFormatError, match=message):
        list(mls.iter_mls_samples(make_mls(**options)))


def test_missing_columns_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dev.parquet"
    pq.write_table(pa.table({"transcript": ["a"]}), path)
    with pytest.raises(FleursFormatError, match="missing columns: audio, begin_time"):
        next(mls.iter_mls_samples(path))


def test_only_the_pinned_development_file_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "dev.parquet"

    monkeypatch.setattr(mls, "hf_hub_download", fake_download)
    assert mls.download_mls_dev() == Path("dev.parquet")
    assert calls == [
        {
            "repo_id": "facebook/multilingual_librispeech",
            "filename": "polish/dev-00000-of-00001.parquet",
            "repo_type": "dataset",
            "revision": mls.MLS_REVISION,
        }
    ]
