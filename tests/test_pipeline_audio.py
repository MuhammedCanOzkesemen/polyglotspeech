from __future__ import annotations

import io

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from polyglotspeech.pipeline.audio import AudioError, AudioLimits, read_recording, resample
from tests.conftest import encode_wav


def _tone(frequency: float, rate: int, seconds: float = 1.0) -> npt.NDArray[np.float32]:
    time = np.arange(round(seconds * rate)) / rate
    return (0.5 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def _encode(audio: npt.NDArray[np.float32], rate: int, **options: str) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, **options)
    return buffer.getvalue()


@pytest.mark.parametrize("rate", [8_000, 22_050, 44_100, 48_000])
def test_resampling_keeps_the_signal_and_its_duration(rate: int) -> None:
    result = resample(_tone(440, rate), rate, 16_000)

    assert result.dtype == np.float32
    assert result.size == 16_000
    inner = slice(800, -800)  # a tone that starts and stops abruptly rings at both ends
    np.testing.assert_allclose(result[inner], _tone(440, 16_000)[inner], atol=0.01)


def test_resampling_removes_what_16_khz_cannot_hold() -> None:
    # Without a filter, 12 kHz would appear as a loud 4 kHz tone.
    result = resample(_tone(12_000, 48_000), 48_000, 16_000)
    assert np.abs(result[800:-800]).max() < 0.01


def test_resampling_does_not_leak_the_end_into_the_beginning() -> None:
    audio = np.zeros(48_000, dtype=np.float32)
    audio[-4_800:] = _tone(440, 48_000, 0.1)
    assert np.abs(resample(audio, 48_000, 16_000)[:4_800]).max() < 0.01


@pytest.mark.parametrize(
    "options",
    [
        {"format": "WAV", "subtype": "PCM_16"},
        {"format": "FLAC"},
        {"format": "OGG", "subtype": "VORBIS"},
        {"format": "OGG", "subtype": "OPUS"},
        {"format": "MP3"},
    ],
    ids=lambda options: "-".join(options.values()),
)
def test_every_supported_format_is_read(options: dict[str, str]) -> None:
    result = read_recording(_encode(_tone(440, 48_000), 48_000, **options))

    assert result.dtype == np.float32
    assert result.size == pytest.approx(16_000, rel=0.1)  # lossy formats pad the ends
    assert np.sqrt(np.mean(result**2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.1)


def test_stereo_becomes_mono() -> None:
    left = _tone(440, 16_000)
    result = read_recording(
        _encode(np.stack([left, np.zeros_like(left)], axis=1), 16_000, format="WAV")
    )
    np.testing.assert_allclose(result, left / 2, atol=1e-3)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"plain text, not audio", "Unsupported format"),
        (b"RIFF" + bytes(100), "damaged"),
        (encode_wav(0), "empty"),
        (encode_wav(0.1, sample_rate=4_000), "between 8 and 96 kHz"),
        (encode_wav(0.1, channels=3), "mono or stereo"),
    ],
    ids=["no bytes", "text", "damaged", "no samples", "low rate", "three channels"],
)
def test_unusable_recordings_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(AudioError, match=message):
        read_recording(data)


def test_invalid_samples_are_refused() -> None:
    audio = _tone(440, 16_000)
    audio[5] = np.nan
    with pytest.raises(AudioError, match="damaged"):
        read_recording(_encode(audio, 16_000, format="WAV", subtype="FLOAT"))


def test_size_and_duration_are_limited() -> None:
    limits = AudioLimits(max_bytes=40_000, max_seconds=1.0)
    assert read_recording(encode_wav(1.0), limits).size == 16_000
    with pytest.raises(AudioError, match="longer than 1 seconds"):
        read_recording(encode_wav(1.1), limits)
    with pytest.raises(AudioError, match="larger than"):
        read_recording(encode_wav(2.0), limits)


def test_a_small_file_cannot_expand_beyond_the_limit() -> None:
    # Ten minutes of silence are a few kilobytes of FLAC.
    data = _encode(np.zeros(600 * 16_000, dtype=np.float32), 16_000, format="FLAC")
    assert len(data) < 100_000
    with pytest.raises(AudioError, match="longer than 60 seconds"):
        read_recording(data)
