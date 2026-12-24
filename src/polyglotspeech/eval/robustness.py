"""Synthetic test conditions: competing talkers, and audio without any speech.

Everything is generated or drawn with a fixed seed, so every model hears exactly the same audio. It
separates models from each other; it does not replace recordings from real rooms and microphones.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import batched, product
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, Recognizer
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.eval.errors import repeats_itself
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

Audio = npt.NDArray[np.float32]

SEED = 20_261_222
# Fewer voices would be intelligible, more would sound like stationary noise.
BABBLE_TALKERS = 6

SILENCE = "silence"  # digital zeros
WHITE = "white noise"
PINK = "pink noise"  # equal energy per octave, close to ventilation and traffic
HUM = "mains hum"  # 50 Hz and its first harmonics
CLIP_SECONDS = (2.0, 10.0, 30.0)
CLIP_LEVELS_DBFS = (-60.0, -30.0)  # a quiet room, and clearly audible noise
CLIP_DRAWS = 3

NOISE = "recorded noise"
ROOM = "recorded room"
RECORDED_NOISES = 150  # without a single failure this rules out more than 2%
RECORDED_ROOMS = 50
RECORDED_SECONDS = 15.0
RECORDED_LEVELS_DBFS = (-30.0, -20.0)

GENERATED = "generated"
RECORDED = "recorded"


def rms(audio: npt.NDArray[np.floating[Any]]) -> float:
    """The level of a waveform."""
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def mix(speech: Audio, noise: npt.NDArray[np.float64], snr_db: float) -> Audio:
    """Add noise at a signal-to-noise ratio, measured over the whole recording.

    Raises:
        ValueError: If one of the two is silent.
    """
    speech_level, noise_level = rms(speech), rms(noise)
    if speech_level == 0 or noise_level == 0:
        raise ValueError("silent audio")
    mixed = speech + noise * (speech_level / noise_level * 10 ** (-snr_db / 20))
    mixed /= max(1.0, float(np.abs(mixed).max()))  # no clipping; the ratio is unchanged
    return mixed.astype(np.float32)


def add_babble(samples: Sequence[FleursSample], snr_db: float) -> Iterator[FleursSample]:
    """Mix every utterance with other utterances of the same split spoken at the same time.

    Recordings of the same sentence are never used as noise. The signal-to-noise ratio is
    measured over the whole utterance, pauses included. The result depends only on the row, not
    on which rows are evaluated.

    Raises:
        ValueError: If the split has too few other sentences or an utterance is silent.
    """
    for sample in samples:
        others = [other for other in samples if other.sample_id != sample.sample_id]
        if len(others) < BABBLE_TALKERS:
            raise ValueError(f"Babble needs at least {BABBLE_TALKERS} other sentences")
        rng = np.random.default_rng([SEED, sample.row_index])
        noise = np.zeros(sample.audio.size, dtype=np.float64)
        for index in rng.choice(len(others), size=BABBLE_TALKERS, replace=False):
            voice = others[index].audio
            # Start at a random point and repeat the recording to the needed length.
            voice = np.resize(np.roll(voice, -int(rng.integers(voice.size))), noise.size)
            noise += voice / max(rms(voice), 1e-9)
        try:
            audio = mix(sample.audio, noise, snr_db)
        except ValueError as error:
            raise ValueError(f"Row {sample.row_index} cannot be mixed: {error}") from error
        yield replace(sample, audio=audio)


@dataclass(frozen=True, slots=True)
class NonSpeechClip:
    """Audio that contains no speech: the only correct transcript is empty."""

    kind: str
    level_dbfs: float | None
    seconds: float
    audio: Audio
    source: str | None = None  # of recorded sounds: the file in RIRS_NOISES


def _noise(kind: str, size: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    if kind == HUM:
        time = np.arange(size) / WHISPER_SAMPLE_RATE
        phases = rng.uniform(0, 2 * np.pi, size=3)
        waves = [
            np.sin(2 * np.pi * 50 * n * time + phase) / n for n, phase in enumerate(phases, start=1)
        ]
        return np.asarray(np.sum(waves, axis=0), dtype=np.float64)
    white = rng.standard_normal(size)
    if kind == WHITE:
        return white
    spectrum = np.fft.rfft(white)
    spectrum[1:] /= np.sqrt(np.arange(1, spectrum.size))
    spectrum[0] = 0
    return np.asarray(np.fft.irfft(spectrum, n=size), dtype=np.float64)


def non_speech_clips() -> list[NonSpeechClip]:
    """The fixed set of clips: silence, and three kinds of noise at two levels."""
    clips = [
        NonSpeechClip(SILENCE, None, s, np.zeros(round(s * WHISPER_SAMPLE_RATE), dtype=np.float32))
        for s in CLIP_SECONDS
    ]
    rng = np.random.default_rng(SEED)
    for kind, level, seconds, _ in product(
        (WHITE, PINK, HUM), CLIP_LEVELS_DBFS, CLIP_SECONDS, range(CLIP_DRAWS)
    ):
        noise = _noise(kind, round(seconds * WHISPER_SAMPLE_RATE), rng)
        noise *= 10 ** (level / 20) / rms(noise)
        clips.append(NonSpeechClip(kind, level, seconds, noise.astype(np.float32)))
    return clips


def recorded_clips(library: AcousticLibrary) -> list[NonSpeechClip]:
    """A fixed draw of recorded sounds without speech, each used once.

    Most are everyday sounds. A few contain voices without intelligible words, such as a crowd.
    """
    rng = np.random.default_rng([SEED, 1])
    clips = []
    for kind, names, count in (
        (NOISE, library.noises, RECORDED_NOISES),
        (ROOM, library.room_noises, RECORDED_ROOMS),
    ):
        drawn = rng.permutation(len(names))[:count]
        for number, index in enumerate(drawn):
            level = RECORDED_LEVELS_DBFS[number % len(RECORDED_LEVELS_DBFS)]
            audio = library.read(names[index])[: round(RECORDED_SECONDS * WHISPER_SAMPLE_RATE)]
            audio = audio * (10 ** (level / 20) / max(rms(audio), 1e-9))
            audio = np.clip(audio, -1, 1).astype(np.float32)
            seconds = round(audio.size / WHISPER_SAMPLE_RATE, 2)
            clips.append(NonSpeechClip(kind, level, seconds, audio, Path(names[index]).stem))
    return clips


def transcribe_non_speech(
    recognizer: Recognizer,
    clips: Sequence[NonSpeechClip],
    language: Language,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Count invented text: every word returned for these clips is a hallucination."""
    if not clips:
        raise ValueError("No clips to transcribe")
    hypotheses: list[Hypothesis] = []
    for batch in batched(clips, batch_size):
        hypotheses += recognizer.recognize([clip.audio for clip in batch], language)
    texts = [hypothesis.text for hypothesis in hypotheses]
    words = [normalize(text, language).split() for text in texts]
    groups: dict[str, list[int]] = {}
    for clip, clip_words in zip(clips, words, strict=True):
        group = groups.setdefault(RECORDED if clip.source else GENERATED, [0, 0])
        group[0] += 1
        group[1] += bool(clip_words)
    return {
        "clips": len(clips),
        "clips_with_text": sum(bool(w) for w in words),
        "clips_with_loops": sum(
            repeats_itself(" ".join(w), text) for w, text in zip(words, texts, strict=True)
        ),
        "invented_words": sum(len(w) for w in words),
        "groups": {
            name: {"clips": count, "clips_with_text": with_text}
            for name, (count, with_text) in groups.items()
        },
        "outputs": [
            {
                "kind": clip.kind,
                "level_dbfs": clip.level_dbfs,
                "seconds": clip.seconds,
                "source": clip.source,
                "text": hypothesis.text,
                "confidence": hypothesis.confidence,
            }
            for clip, hypothesis in zip(clips, hypotheses, strict=True)
        ],
    }
