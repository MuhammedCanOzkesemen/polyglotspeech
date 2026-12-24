"""Shared test fixtures.

Unit tests never touch the network. ``make_fleurs_parquet`` writes a small Parquet file with
the same schema as the real FLEURS files, using synthetic sine-wave audio.
"""

from __future__ import annotations

import io
import os
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

# On Windows, use rapidfuzz's pure-Python implementation (an option rapidfuzz supports and
# tests upstream), set before jiwer imports rapidfuzz. Smart App Control blocks the native
# modules of recent rapidfuzz releases on the development machine; their files match the
# PyPI wheels byte for byte. Results are identical; Linux CI tests the native code.
# Even then rapidfuzz tries to load one native helper, which Smart App Control may block with a
# notification. Marking it as missing selects rapidfuzz's own fallback without touching the file.
if sys.platform == "win32":  # pragma: no cover - platform specific
    os.environ.setdefault("RAPIDFUZZ_IMPLEMENTATION", "python")
    sys.modules["rapidfuzz._feature_detector_cpp"] = None  # type: ignore[assignment]

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from polyglotspeech.data.acoustics import AcousticLibrary

FleursParquetFactory = Callable[..., Path]

# Column types of the real FLEURS Parquet files (class labels are stored as integers).
FLEURS_SCHEMA = pa.schema(
    [
        ("id", pa.int32()),
        ("num_samples", pa.int32()),
        ("path", pa.string()),
        ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("transcription", pa.string()),
        ("raw_transcription", pa.string()),
        ("gender", pa.int64()),
    ]
)


def encode_wav(
    seconds: float, sample_rate: int = 16_000, channels: int = 1, frequency: float = 440.0
) -> bytes:
    """Return WAV bytes containing a sine tone."""
    num_samples = round(seconds * sample_rate)
    time = np.arange(num_samples, dtype=np.float32) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * frequency * time).astype(np.float32)
    data = np.repeat(tone[:, None], channels, axis=1)
    buffer = io.BytesIO()
    sf.write(buffer, data, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture
def make_fleurs_parquet(tmp_path: Path) -> FleursParquetFactory:
    """Return a factory that writes a FLEURS-like Parquet file and returns its path."""

    def factory(
        durations: Sequence[float] = (1.0, 2.0, 0.5),
        sample_rate: int = 16_000,
        channels: int = 1,
        audio_bytes: Sequence[bytes | None] | None = None,
        drop_columns: Sequence[str] = (),
        row_overrides: Mapping[int, Mapping[str, Any]] | None = None,
        name: str = "test.parquet",
    ) -> Path:
        """Write the file. ``row_overrides`` maps a row index to column values to replace."""
        rows: list[dict[str, Any]] = []
        for index, seconds in enumerate(durations):
            encoded = (
                audio_bytes[index]
                if audio_bytes is not None
                else encode_wav(seconds, sample_rate, channels)
            )
            rows.append(
                {
                    "id": 1000 + index,
                    "num_samples": round(seconds * 16_000),
                    "path": f"{index}.wav",
                    "audio": {"bytes": encoded, "path": f"{index}.wav"},
                    "transcription": f"sentence number {index}",
                    "raw_transcription": f"Sentence number {index}.",
                    "gender": index % 2,
                }
            )
        for index, values in (row_overrides or {}).items():
            rows[index].update(values)
        table = pa.Table.from_pylist(rows, schema=FLEURS_SCHEMA)
        if drop_columns:
            table = table.drop_columns(list(drop_columns))
        path = tmp_path / name
        pq.write_table(table, path)
        return path

    return factory


@pytest.fixture
def acoustics(tmp_path: Path) -> AcousticLibrary:
    """A small archive with the names and formats of RIRS_NOISES."""
    rng = np.random.default_rng(0)

    def wav(samples: npt.NDArray[np.float64]) -> bytes:
        buffer = io.BytesIO()
        sf.write(buffer, samples, 16_000, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    def noise(seconds: float, channels: int = 1) -> bytes:
        return wav(0.1 * rng.standard_normal((round(seconds * 16_000), channels)).clip(-3, 3))

    echo = np.zeros((4_000, 2))
    echo[100, 0], echo[2_100, 0] = 0.8, 0.4  # the direct sound after 100 samples, one echo
    echo[:, 1] = 0.1  # another microphone
    path = tmp_path / "rirs_noises.zip"
    real = "RIRS_NOISES/real_rirs_isotropic_noises"
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(3):
            archive.writestr(f"RIRS_NOISES/pointsource_noises/noise-{i}.wav", noise(6))
        archive.writestr("RIRS_NOISES/pointsource_noises/noise-short.wav", noise(2))
        archive.writestr("RIRS_NOISES/pointsource_noises/noise_list", "text")
        archive.writestr(f"{real}/RVB2014_type1_noise_largeroom1_1.wav", noise(16, 2))
        archive.writestr(f"{real}/RVB2014_type1_rir_largeroom1_far_angla.wav", wav(echo))
        archive.writestr(f"{real}/RVB2014_type1_rir_largeroom1_near_angla.wav", wav(echo))
        archive.writestr(f"{real}/air_type1_air_phone_bt_office_hhp.wav", wav(echo))
        archive.writestr(f"{real}/air_type1_air_phone_office_hfrp.wav", wav(echo))
        archive.writestr(f"{real}/air_type1_air_binaural_office_0_1.wav", wav(echo))
        archive.writestr(f"{real}/RWCP_type1_rir_circle_ane_1.wav", wav(echo))
    return AcousticLibrary(path)
