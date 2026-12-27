"""Is the tongue twister of the trial cut off, or is it not recognised?

Plan: docs/short-words.md, section 5. Two people say it in recordings of Wikimedia Commons
(CC BY-SA 3.0, pages 846769 and 1160149). Ordinary sentences are the validation set of FLEURS.

    python scripts/sentence_ends_study.py SUMMARY.json
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from short_words_study import RATE, SOURCE, ask, in_room, spoken_part

PAGES = {"longer": "846769", "exact": "1160149"}
SENTENCE = "w szczebrzeszynie chrząszcz brzmi w trzcinie"
SENTENCES = 120
CUTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
ROOMS = {"studio": None, "voice -30": (-30.0, -60.0), "voice -45": (-45.0, -60.0)}
Audio = Any


def ends(said: str, text: str) -> tuple[bool, bool]:
    """Whether the first and the last word are there, in their places."""
    words, found = said.split(), text.split()
    return bool(found) and words[0] == found[0], bool(found) and words[-1] == found[-1]


def recordings() -> dict[str, Audio]:
    from polyglotspeech.pipeline.audio import read_recording

    address = f"{SOURCE}&prop=imageinfo&iiprop=url&pageids={'|'.join(PAGES.values())}"
    pages = json.loads(ask(address))["query"]["pages"]
    found = {str(page["pageid"]): page["imageinfo"][0]["url"] for page in pages}
    return {
        name: spoken_part(read_recording(ask(found[page])))
        for name, page in PAGES.items()
    }


def main() -> int:
    import soundfile as sf

    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.data import Split, download_split, iter_samples, load_acoustics
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SoundCheck,
        SpeechPipeline,
    )
    from polyglotspeech.text import normalize

    language = Language.POLISH
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS)
    detector = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.ANSWERS])
    pipeline = SpeechPipeline(model, detector, sound_check=SoundCheck.load())
    library = load_acoustics()

    def write(audio: Audio) -> str:
        file = io.BytesIO()
        sf.write(file, audio, RATE, format="WAV", subtype="PCM_16")
        return normalize(pipeline.transcribe(file.getvalue(), language).text, language)

    result: dict[str, Any] = {"twister": [], "sentences": {}}
    for number, (name, audio) in enumerate(recordings().items()):
        for room, levels in ROOMS.items():
            for side in ("start", "end"):
                for cut in CUTS if side == "end" else CUTS[1:]:
                    size = round(cut * RATE)
                    part = audio[size:] if side == "start" else audio[: audio.size - size]
                    if levels:
                        # In a room, the cut is one of the recording: nothing follows the word.
                        whole = in_room(part, *levels, 700 + number, library)
                        first = RATE if side == "start" else 0
                        last = RATE + part.size if side == "end" and cut else None
                        part = whole[first:last]
                    text = write(part)
                    row = {"recording": name, "room": room, "side": side, "cut": cut}
                    # The longer one goes on with another line, which stays out of the output.
                    row["text"] = " ".join(text.split()[: len(SENTENCE.split()) + 1])
                    result["twister"].append(row)
                    print("TWISTER", *row.values(), sep=" | ")
    # The sentence of the longer recording ends somewhere: every tenth of a second is tried.
    longer = recordings()["longer"]
    for tenth in range(20, 45):
        text = write(longer[: tenth * RATE // 10])
        shown = " ".join(text.split()[: len(SENTENCE.split()) + 1])
        result["twister"].append({"recording": "longer", "until": tenth / 10, "text": shown})
        print("UNTIL", tenth / 10, shown, sep=" | ")

    samples = list(iter_samples(download_split(language, Split.VALIDATION), language))
    chosen = [samples[number * len(samples) // SENTENCES] for number in range(SENTENCES)]
    found = []
    for sample in chosen:
        said = normalize(sample.raw_transcription, language)
        found.append(ends(said, write(np.asarray(sample.audio, dtype=np.float32))))
    result["sentences"] = {
        "recordings": len(found),
        "first_word": sum(first for first, _ in found),
        "last_word": sum(last for _, last in found),
        "both": sum(first and last for first, last in found),
    }
    print("SENTENCES", result["sentences"])
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
