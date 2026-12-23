"""Read a user's recording into the 16 kHz mono waveform that the models expect.

The recording is untrusted input and stays in memory: nothing is written to disk or logged.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import soundfile as sf

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE

# Checked before decoding, so libsndfile's parsers for rare formats never see the data.
_SIGNATURES = (b"RIFF", b"fLaC", b"OggS", b"ID3")  # WAV, FLAC, Ogg (Vorbis, Opus), MP3 with tags
_MIN_SAMPLE_RATE = 8_000
_MAX_SAMPLE_RATE = 96_000
_MAX_CHANNELS = 2


class AudioError(ValueError):
    """The recording cannot be used. The message is safe to show to the user."""


@dataclass(frozen=True, slots=True)
class AudioLimits:
    """Largest accepted recording."""

    max_bytes: int = 25 * 1024 * 1024  # 60 s of 48 kHz stereo WAV is 11 MB in 16-bit
    max_seconds: float = 60.0


DEFAULT_LIMITS = AudioLimits()


def _is_supported(data: bytes) -> bool:
    # MP3 without tags starts with a frame header: eleven bits set.
    mp3_frame = len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0
    return data.startswith(_SIGNATURES) or mp3_frame


def resample(audio: npt.NDArray[np.float32], source: int, target: int) -> npt.NDArray[np.float32]:
    """Change the sampling rate with an FFT, which removes frequencies the target cannot hold.

    Suitable for complete recordings, not for streaming.
    """
    if source == target:
        return audio
    divisor = math.gcd(source, target)
    down, up = source // divisor, target // divisor
    # The FFT treats the signal as periodic. 100 ms of silence keeps the end from leaking into
    # the beginning, and a multiple of ``down`` keeps the duration exact.
    blocks = math.ceil((audio.size + source // 10) / down)
    size, new_size = blocks * down, blocks * up
    spectrum = np.fft.rfft(audio, size)[: new_size // 2 + 1]
    resampled = np.fft.irfft(spectrum, new_size) * (new_size / size)
    return resampled[: math.ceil(audio.size * target / source)].astype(np.float32)


def read_recording(data: bytes, limits: AudioLimits = DEFAULT_LIMITS) -> npt.NDArray[np.float32]:
    """Decode WAV, FLAC, Ogg or MP3 bytes to a 16 kHz mono waveform.

    Raises:
        AudioError: If the recording is empty, too large, too long, damaged or not supported.
    """
    if not data:
        raise AudioError("The recording is empty")
    if len(data) > limits.max_bytes:
        raise AudioError(f"The recording is larger than {limits.max_bytes // 1024**2} MB")
    if not _is_supported(data):
        raise AudioError("Unsupported format; use WAV, FLAC, Ogg or MP3")
    try:
        with sf.SoundFile(io.BytesIO(data)) as file:
            rate, channels = int(file.samplerate), int(file.channels)
            if not _MIN_SAMPLE_RATE <= rate <= _MAX_SAMPLE_RATE or channels > _MAX_CHANNELS:
                raise AudioError("Use mono or stereo audio between 8 and 96 kHz")
            # A small compressed file can hold hours of audio: never decode beyond the limit.
            allowed = int(limits.max_seconds * rate)
            samples = file.read(allowed + 1, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError) as error:
        raise AudioError("The recording is damaged and cannot be read") from error
    if samples.shape[0] == 0:
        raise AudioError("The recording is empty")
    if samples.shape[0] > allowed:
        raise AudioError(f"The recording is longer than {limits.max_seconds:g} seconds")
    if not np.isfinite(samples).all():
        raise AudioError("The recording is damaged and cannot be read")
    mono: npt.NDArray[np.float32] = samples.mean(axis=1, dtype=np.float32)
    return resample(mono, rate, WHISPER_SAMPLE_RATE)
