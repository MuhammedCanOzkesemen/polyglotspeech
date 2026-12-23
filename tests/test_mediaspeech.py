from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polyglotspeech.data import mediaspeech
from polyglotspeech.data.fleurs import FleursFormatError
from tests.conftest import encode_wav


def _file(tmp_path: Path, count: int = 7, sample_rate: int = 16_000, **changes: Any) -> Path:
    rows = [
        {
            "audio": {"bytes": encode_wav(0.5, sample_rate), "path": f"clip-{i}.flac"},
            "sentence": f"cümle {i}",
            **changes,
        }
        for i in range(count)
    ]
    path = tmp_path / "tr.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_every_third_clip_is_used(tmp_path: Path) -> None:
    samples = list(mediaspeech.iter_mediaspeech_samples(_file(tmp_path)))

    assert [(s.row_index, s.sample_id, s.raw_transcription) for s in samples] == [
        (0, 0, "cümle 0"),
        (3, 3, "cümle 3"),
        (6, 6, "cümle 6"),
    ]
    assert samples[0].duration_seconds == pytest.approx(0.5)
    assert (samples[0].speaker_id, samples[0].position) == (None, None)


def test_clips_that_a_model_was_trained_on_are_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mediaspeech, "SEEN_IN_TRAINING", {"clip-3"})
    samples = mediaspeech.iter_mediaspeech_samples(_file(tmp_path), limit=2)
    assert [sample.row_index for sample in samples] == [0, 6]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sentence": " "}, "empty transcript"),
        ({"sample_rate": 8_000}, "8000 Hz"),
        ({"audio": {"bytes": b"", "path": None}}, "no file name"),
    ],
)
def test_unexpected_clips_are_refused(tmp_path: Path, changes: Any, message: str) -> None:
    with pytest.raises(FleursFormatError, match=message):
        list(mediaspeech.iter_mediaspeech_samples(_file(tmp_path, **changes)))


def test_a_file_without_transcripts_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "tr.parquet"
    pq.write_table(pa.table({"audio": ["x"]}), path)
    with pytest.raises(FleursFormatError, match="missing columns: sentence"):
        next(mediaspeech.iter_mediaspeech_samples(path))


def test_the_download_is_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: dict[str, str] = {}

    def download(**options: str) -> str:
        requested.update(options)
        return "file"

    monkeypatch.setattr(mediaspeech, "hf_hub_download", download)
    assert mediaspeech.download_mediaspeech() == Path("file")
    assert requested["revision"] == mediaspeech.MEDIASPEECH_REVISION
    assert requested["filename"].startswith("tr/")
