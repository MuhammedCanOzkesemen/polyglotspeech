"""Is a short sound speech, or a cough, a breath or a key?

The voice detector hears speech in many sounds of a person, and a speech model then writes a word.
CED (Apache 2.0), a small classifier of everyday sounds, gives a second opinion that does not depend
on the text or the language. One score joins it with the probability of the detector. Its weights
and its limit were chosen on one set of recordings and checked on another (docs/sound-check.md).

CED runs in sherpa-onnx, which is not a dependency of the project; see requirements/engines.txt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, ModelSpec
from polyglotspeech.pipeline.speech import Piece, at_level

CED = ModelSpec(
    "k2-fsa/sherpa-onnx-ced-base-audio-tagging-2024-04-19",
    "6c64f5ae637788ad51e138fdaaa4a49686b4eb91",
)
_LEVEL_DBFS = -20.0  # every sound is heard equally loud, as by the detector
_AROUND_SECONDS = 1.0
_MIN_SECONDS = 0.25  # the network fails for shorter audio
_CLASSES = 527
_LOWEST = 1e-3  # smaller probabilities mean nothing

SPEECH_CLASSES = (
    "Speech",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Conversation",
    "Narration, monologue",
)
OTHER_CLASSES = (
    "Cough",
    "Throat clearing",
    "Sneeze",
    "Sniff",
    "Breathing",
    "Wheeze",
    "Snoring",
    "Gasp",
    "Pant",
    "Snort",
    "Sigh",
    "Laughter",
    "Giggle",
    "Chuckle, chortle",
    "Belly laugh",
    "Snicker",
    "Typing",
    "Computer keyboard",
    "Typewriter",
    "Tap",
    "Writing",
    "Clicking",
    "Crumpling, crinkling",
    "Knock",
    "Burping, eructation",
    "Hiccup",
    "Groan",
    "Grunt",
    "Crying, sobbing",
    "Tick",
    "Mouse",
)
# From scripts/microphone_study.py fit: one weight per feature, the constant, and the limit.
WEIGHTS = (0.8091, -0.1040, -0.2240, 0.8169, -0.6835)
CONSTANT = -5.2961
LIMIT = -2.5160  # keeps 98% of the short words that chose it

Audio = npt.NDArray[np.float32]
Classes = Mapping[str, float]


def features(probability: float, alone: Classes, around: Classes) -> tuple[float, ...]:
    """What the score is made of: the detector, and the classes of the sound without and with 1 s
    of the recording on both sides."""

    def highest(classes: Classes, names: Sequence[str]) -> float:
        return math.log(max(_LOWEST, *(classes.get(name, 0.0) for name in names)))

    return (
        math.log((probability + 1e-4) / (1 - probability + 1e-4)),
        highest(alone, SPEECH_CLASSES),
        highest(alone, OTHER_CLASSES),
        highest(around, SPEECH_CLASSES),
        highest(around, OTHER_CLASSES),
    )


class SoundCheck:
    """Decides about short speech. Use :meth:`load`; the constructor keeps the class testable."""

    def __init__(self, classify: Callable[[Audio], Classes]) -> None:
        self._classify = classify

    @classmethod
    def load(cls) -> SoundCheck:
        """Download (87 MB) and load CED. It uses one thread of the processor."""
        import sherpa_onnx  # optional dependency, imported on use
        from huggingface_hub import snapshot_download

        files = ["model.int8.onnx", "class_labels_indices.csv"]
        root = Path(snapshot_download(CED.repo_id, revision=CED.revision, allow_patterns=files))
        tagger = sherpa_onnx.AudioTagging(
            sherpa_onnx.AudioTaggingConfig(
                model=sherpa_onnx.AudioTaggingModelConfig(ced=str(root / files[0]), num_threads=1),
                labels=str(root / files[1]),
                top_k=_CLASSES,
            )
        )

        def classify(audio: Audio) -> Classes:
            stream = tagger.create_stream()
            stream.accept_waveform(WHISPER_SAMPLE_RATE, audio)
            return {event.name: float(event.prob) for event in tagger.compute(stream)}

        return cls(classify)

    def classes(self, audio: Audio) -> Classes:
        """Probabilities by the name of the class."""
        missing = round(_MIN_SECONDS * WHISPER_SAMPLE_RATE) - audio.size
        return self._classify(np.pad(at_level(audio, _LEVEL_DBFS), (0, max(0, missing))))

    def score(self, audio: Audio, pieces: Sequence[Piece]) -> float:
        """Higher means more like speech. Looks at the longest piece."""
        longest = max(pieces, key=lambda piece: piece.speech_seconds)
        more = round(_AROUND_SECONDS * WHISPER_SAMPLE_RATE)
        found = features(
            max(piece.probability for piece in pieces),
            self.classes(audio[longest.start : longest.end]),
            self.classes(audio[max(0, longest.start - more) : longest.end + more]),
        )
        return CONSTANT + sum(w * x for w, x in zip(WEIGHTS, found, strict=True))

    def is_speech(self, audio: Audio, pieces: Sequence[Piece]) -> bool:
        return self.score(audio, pieces) >= LIMIT
