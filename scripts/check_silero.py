"""Compare our Silero VAD network with the official ONNX model on real speech and noise.

Needs onnxruntime, which the project itself does not use:
``uv run --with onnxruntime==1.32.0 python scripts/check_silero.py``
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from polyglotspeech.data import Split, download_split, iter_samples
from polyglotspeech.eval.robustness import add_babble, non_speech_clips
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.silero import CHUNK_SAMPLES, import_silero_vad, load_network

UTTERANCES = 10  # per language, clean and with babble at 5 dB
TOLERANCE = 0.001


def main() -> int:
    recordings = [clip.audio for clip in non_speech_clips()]
    for language in Language:
        path = download_split(language, Split.VALIDATION)
        samples = list(iter_samples(path, language, limit=UTTERANCES))
        recordings += [s.audio for s in samples]
        recordings += [s.audio for s in add_babble(samples, 5.0)]

    predict = load_network()
    official = import_silero_vad().load_silero_vad(onnx=True)
    largest, chunks, speech = 0.0, 0, 0
    for audio in recordings:
        ours = np.array(predict(audio))
        official.reset_states()
        padded = np.pad(audio, (0, -audio.size % CHUNK_SAMPLES)).reshape(-1, CHUNK_SAMPLES)
        theirs = np.array([official(torch.tensor(chunk), 16_000).item() for chunk in padded])
        largest = max(largest, float(np.abs(ours - theirs).max()))
        chunks += len(theirs)
        speech += int((theirs >= 0.5).sum())
    print(
        f"{len(recordings)} recordings, {chunks} chunks ({speech} speech): "
        f"largest difference {largest:.6f}, allowed {TOLERANCE}"
    )
    return 0 if largest <= TOLERANCE and speech > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
