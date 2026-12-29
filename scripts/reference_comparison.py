"""The reference and the new system on the same recordings, from the file to the text.

- ``reference``: the system of the voice trial, which transcribes every short sound once
- ``twice``: transcribes unclear short speech twice and shows only a repeated text (docs/silence.md)
- ``check``: asks the sound check instead (docs/sound-check.md)

None of the recordings chose a weight or a limit: other words of the Multilingual Spoken Words
Corpus, the people of the "test" part of VocalSound (its name there; it is none of our final test
sets), short speech of real microphones, and sentences of the FLEURS validation split.

    python scripts/reference_comparison.py run pl|en MICROPHONE REPORT.jsonl
    python scripts/reference_comparison.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from microphone_study import CLIPS, RATE, SIMULATED, cached_words, evenly, real, through
from silence_study import PER_WORD, SOUND_SECONDS, VOCALSOUND

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.engines import TRANSFORMERS
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import Split, download_split, iter_samples, load_acoustics
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.robustness import Audio
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    SoundCheck,
    SpeechPipeline,
)
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.text import normalize

WORDS, PER_CLASS, SENTENCES, REAL = 70, 14, 40, 120
SYSTEMS = ("reference", "twice", "check")
Row = dict[str, Any]


def words(language: Language) -> list[tuple[str, Audio]]:
    """Those that neither chose the limit nor confirmed it."""
    seen: dict[str, int] = defaultdict(int)
    left = []
    for answer in cached_words(language.value):
        seen[answer.word] += 1
        if seen[answer.word] > PER_WORD:
            left.append(answer)
    used = {id(answer) for answer in evenly(left, CLIPS)}
    fresh = [answer for answer in left if id(answer) not in used]
    return [(answer.word, answer.audio) for answer in evenly(fresh, WORDS)]


def sounds() -> Iterator[tuple[str, Audio]]:
    """Laughter, sighs, coughs, throats, sneezes and sniffs of other people."""
    repository, revision = VOCALSOUND
    path = hf_hub_download(
        repository, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=revision
    )
    file = pq.ParquetFile(path)
    names = file.read(columns=["answer"]).column("answer").to_pylist()
    places: dict[str, list[int]] = defaultdict(list)
    for number, name in enumerate(names):
        places[name].append(number)
    chosen = {number for found in places.values() for number in evenly(found, PER_CLASS)}
    number = 0
    for batch in file.iter_batches(32, columns=["audio", "answer"]):
        for row in batch.to_pylist():
            if number in chosen:
                audio = read_recording(row["audio"]["bytes"], AudioLimits(max_seconds=60))
                loud = np.flatnonzero(np.abs(audio) > 0.1 * np.abs(audio).max())
                if loud.size:
                    start = max(0, int(loud[0]) - RATE // 10)
                    yield row["answer"], audio[start : start + round(SOUND_SECONDS * RATE)]
            number += 1


def recordings(language: Language, microphone: str) -> Iterator[Row]:
    if microphone == "sentences":
        path = download_split(language, Split.VALIDATION)
        for sample in iter_samples(path, language, limit=SENTENCES):
            yield {"kind": "sentence", "said": sample.raw_transcription, "audio": sample.audio}
        return
    if microphone not in SIMULATED:
        yield from evenly(list(real(language, microphone)), REAL)
        return
    library = load_acoustics()
    for number, (word, audio) in enumerate(words(language), start=5000):
        recording = through(microphone, audio, 0.0, number, library)
        yield {"kind": "word", "said": word, "audio": recording}
    for number, (name, audio) in enumerate(sounds(), start=6000):
        quieter = float(np.random.default_rng([47, number]).uniform(0, SIMULATED[microphone][1]))
        recording = through(microphone, audio, -quieter, number, library)
        yield {"kind": "sound", "said": "", "name": name, "audio": recording}


def encoded(audio: Audio) -> bytes:
    file = io.BytesIO()
    sf.write(file, audio, RATE, format="WAV", subtype="PCM_16")
    return file.getvalue()


def run(code: str, microphone: str, output: Path) -> None:
    language = Language(code)
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    once = SileroDetector.load(settings)
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS)
    pipelines = {
        "reference": SpeechPipeline(model, once),
        "twice": SpeechPipeline(model, SileroDetector.load(replace(settings, confirm_below=0.98))),
        "check": SpeechPipeline(model, once, sound_check=SoundCheck.load()),
    }
    rows = []
    for number, recording in enumerate(recordings(language, microphone)):
        data = encoded(recording["audio"])
        if number == 0:
            for pipeline in pipelines.values():
                pipeline.transcribe(data, language)  # the first call is slower
        said = normalize(recording["said"], language)
        row = {"language": code, "microphone": microphone, "kind": recording["kind"]}
        row |= {"name": recording.get("name", ""), "number": number}
        for name, pipeline in pipelines.items():
            result = pipeline.transcribe(data, language)
            text = normalize(result.text, language)
            row[name] = {
                "text": bool(text),
                "right": bool(said) and text == said,
                "errors": word_errors(said, text).errors if said else len(text.split()),
                "seconds": round(result.total_seconds, 3),
                "heard": result.speech_found,
                "written": result.text if recording["kind"] == "sound" else None,
            }
        rows.append(row | {"words": len(said.split())})
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def compare(folder: Path, output: Path) -> None:
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for path in sorted(folder.rglob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            groups[row["language"], row["microphone"], row["kind"]].append(row)
            if row["microphone"] in SIMULATED:
                groups[row["language"], "all simulated", row["kind"]].append(row)
    results = []
    for (language, microphone, kind), rows in groups.items():
        for system in SYSTEMS:
            found = [row[system] for row in rows]
            result: Row = {
                "language": language,
                "microphone": microphone,
                "kind": kind,
                "system": system,
                "recordings": len(rows),
                "with_text": sum(f["text"] for f in found),
                "right": sum(f["right"] for f in found),
                "lost": sum(row["reference"]["right"] and not row[system]["right"] for row in rows),
                "won": sum(row[system]["right"] and not row["reference"]["right"] for row in rows),
                "median_seconds": round(median(f["seconds"] for f in found), 2),
            }
            if total := sum(row["words"] for row in rows):
                result["wer"] = round(100 * sum(f["errors"] for f in found) / total, 2)
            results.append(result)
            print("RESULT", *result.values(), sep=" | ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "run":
        run(rest[0], rest[1], Path(rest[2]))
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
