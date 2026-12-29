"""Write a session like the one of tools/recorder.html, from public recordings.

With it, the whole microphone test runs with a real model, and nobody has to upload a voice:

    python scripts/smoke_microphone.py FOLDER [LANGUAGE]
    polyglotspeech microphone --route tr=bitig-large-v1@ctranslate2 --recordings FOLDER ...

The "laptop" is the same recording 12 dB quieter, as in our first test. It is a functional check,
not an evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from polyglotspeech.data import Split, download_split, iter_samples
from polyglotspeech.data.recordings import SESSION_FILE
from polyglotspeech.eval.system import Request
from polyglotspeech.languages import Language

LEVELS = {"headset": 1.0, "laptop": 0.25}


def main(folder: Path, language: Language = Language.TURKISH) -> None:
    folder.mkdir(parents=True)
    takes = []
    samples = iter_samples(download_split(language, Split.VALIDATION), language, limit=2)
    for number, sample in enumerate(samples, start=1):
        for device, level in LEVELS.items():
            name = f"{language.value}-sentence-{number:02d}"
            file = f"{name}.{device}.wav"
            request = Request.from_audio(sample.audio * level, language)
            (folder / file).write_bytes(request.recording)
            takes.append(
                {
                    "id": name,
                    "kind": "sentence",
                    "device": device,
                    "language": language.value,
                    "reference": sample.raw_transcription,
                    "file": file,
                    "run": 0,
                    "start": number,
                }
            )
    (folder / SESSION_FILE).write_text(json.dumps({"takes": takes}), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(Language, sys.argv[2:3]))
