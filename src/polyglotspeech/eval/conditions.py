"""Make clean recordings difficult: real noise, real rooms, or both (experiment C1).

Noise and room depend only on the utterance, never on the model or on which utterances are
evaluated. An utterance has the same noise at every level and the same room with and without
noise, so the versions differ in one thing at a time.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.data.mediaspeech import MediaSpeechSample
from polyglotspeech.eval.robustness import Audio, mix, rms

SEED = 20_261_225
_NOISE, _ROOM = 0, 1  # separate random numbers for the two draws
_MIN_NOISE_LEVEL = 1e-4  # quieter parts of a noise recording are pauses
_ATTEMPTS = 50


@dataclass(frozen=True, slots=True)
class Condition:
    """What is done to a recording: first the room, then noise at a signal-to-noise ratio."""

    room: bool = False
    snr_db: float | None = None


CLEAN = "clean"
CONDITIONS = {
    CLEAN: Condition(),
    "noise-10": Condition(snr_db=10.0),
    "noise-5": Condition(snr_db=5.0),
    "noise-0": Condition(snr_db=0.0),
    "room": Condition(room=True),
    "room-noise-10": Condition(room=True, snr_db=10.0),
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
            noise = _draw_noise(library, audio.size, rng)
            audio = mix(audio, noise.astype(np.float64), condition.snr_db)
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


def _draw_noise(library: AcousticLibrary, size: int, rng: np.random.Generator) -> Audio:
    """Part of a random noise from a random point, repeated if it is too short."""
    for _ in range(_ATTEMPTS):
        noise = library.read(library.noises[rng.integers(len(library.noises))])
        part = np.resize(np.roll(noise, -int(rng.integers(noise.size))), size)
        if rms(part) >= _MIN_NOISE_LEVEL:
            return part
    raise ValueError("The noises of the archive are silent")
