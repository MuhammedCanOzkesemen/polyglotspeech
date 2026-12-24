"""Make clean recordings difficult: real noise, real rooms, or both (experiment C1).

Noise and room depend only on the utterance, never on the model or on which utterances are
evaluated. An utterance has the same noise at every level and the same room with and without
noise, so the versions differ in one thing at a time.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.data.mediaspeech import MediaSpeechSample
from polyglotspeech.eval.robustness import Audio, mix, rms

SEED = 20_261_225
_NOISE, _ROOM, _WAITING = 0, 1, 2  # separate random numbers for the draws
_MIN_NOISE_LEVEL = 1e-4  # quieter parts of a noise recording are pauses
_ATTEMPTS = 50

# Before and after the speech, as when somebody presses the button early and releases it late.
WAITING_SECONDS = 5.0
WAITING_NOISE_DB = 30.0  # the room is this much quieter than the speech
MAX_SECONDS = 30.0  # longer audio would be cut into pieces, which is a different test


@dataclass(frozen=True, slots=True)
class Condition:
    """What is done to a recording: first the room, then noise at a signal-to-noise ratio.

    ``waiting`` puts a quiet room before and after the speech.
    """

    room: bool = False
    snr_db: float | None = None
    waiting: bool = False


CLEAN = "clean"
CONDITIONS = {
    CLEAN: Condition(),
    "noise-10": Condition(snr_db=10.0),
    "noise-5": Condition(snr_db=5.0),
    "noise-0": Condition(snr_db=0.0),
    "room": Condition(room=True),
    "room-noise-10": Condition(room=True, snr_db=10.0),
    "waiting": Condition(waiting=True),
}


def degrade[S: (FleursSample, MediaSpeechSample)](
    samples: Iterable[S], condition: Condition, library: AcousticLibrary
) -> Iterator[S]:
    """Apply a condition to every sample."""
    for sample in samples:
        audio = sample.audio
        if condition.room:
            rng = np.random.default_rng([SEED, _ROOM, sample.row_index])
            room = library.rooms[rng.integers(len(library.rooms))]
            audio = add_room(audio, library.read(room[rng.integers(len(room))]))
        if condition.snr_db is not None:
            rng = np.random.default_rng([SEED, _NOISE, sample.row_index])
            noise = _draw_noise(library, library.noises, audio.size, rng)
            audio = mix(audio, noise.astype(np.float64), condition.snr_db)
        if condition.waiting:
            rng = np.random.default_rng([SEED, _WAITING, sample.row_index])
            audio = add_waiting(audio, library, rng)
        yield replace(sample, audio=audio)


def add_room(audio: Audio, response: Audio) -> Audio:
    """Let a recording sound as in the room of an impulse response, at its original level.

    The delay before the direct sound is removed, so words keep their place. Reverberation after
    the end of the recording is cut off, as it is when somebody releases the button.
    """
    response = response[int(np.argmax(np.abs(response))) :]
    size = audio.size + response.size
    spectrum = np.fft.rfft(audio, size) * np.fft.rfft(response, size)
    wet = np.fft.irfft(spectrum, size)[: audio.size]
    wet *= rms(audio) / max(rms(wet), 1e-9)
    wet /= max(1.0, float(np.abs(wet).max()))
    return wet.astype(np.float32)


def add_waiting(audio: Audio, library: AcousticLibrary, rng: np.random.Generator) -> Audio:
    """Put a quiet, real room before, under and after the speech."""
    rate = WHISPER_SAMPLE_RATE
    room = max(0, round(MAX_SECONDS * rate) - audio.size) // 2
    before = min(round(WAITING_SECONDS * rate), room)
    longer = np.zeros(audio.size + 2 * before, dtype=np.float32)
    longer[before : before + audio.size] = audio
    noise = _draw_noise(library, library.room_noises, longer.size, rng)
    noise *= rms(audio) * 10 ** (-WAITING_NOISE_DB / 20) / rms(noise)
    longer += noise
    return (longer / max(1.0, float(np.abs(longer).max()))).astype(np.float32)


def _draw_noise(
    library: AcousticLibrary, names: Sequence[str], size: int, rng: np.random.Generator
) -> Audio:
    """Part of a random noise from a random point, repeated if it is too short."""
    for _ in range(_ATTEMPTS):
        noise = library.read(names[int(rng.integers(len(names)))])
        part = np.resize(np.roll(noise, -int(rng.integers(noise.size))), size)
        if rms(part) >= _MIN_NOISE_LEVEL:
            return part
    raise ValueError("The noises of the archive are silent")
