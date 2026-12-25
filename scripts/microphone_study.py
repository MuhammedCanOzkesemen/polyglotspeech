"""Is the limit of 0.98 for "unclear" speech right for other microphones as well?

A short sound below this probability is transcribed twice, and only a repeated text is shown
(docs/silence.md). The limit was chosen on one set of recordings. Here, other words and other
sounds are recorded by simulated microphones, and real ones are added: headsets and a table
microphone in meetings (AMI), and people's own microphones at home (EdAcc, and the Polish
validation split of Speech-MASSIVE, CC BY-NC-SA 4.0: only for this non-commercial evaluation).

Every clip is transcribed twice, whatever its probability, so every limit can be compared.

    python scripts/microphone_study.py texts pl|en MICROPHONE REPORT.jsonl
    python scripts/microphone_study.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from short_answers_study import WORDS, corpus_words
from silence_study import (
    PER_SOUND,
    PER_WORD,
    RATE,
    SECONDS,
    SOUND_SECONDS,
    everyday_sounds,
    recorded,
    room,
    scaled,
)

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import (
    AMI_HEADSET,
    AMI_TABLE,
    EDACC,
    download_conversations,
    iter_conversation_samples,
    load_acoustics,
)
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.eval.conditions import add_room
from polyglotspeech.eval.robustness import Audio
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import AudioLimits, read_recording, resample
from polyglotspeech.pipeline.speech import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    find_speech,
    is_short,
)
from polyglotspeech.text import normalize

SETTINGS = DETECTION_SETTINGS[DetectionMode.ANSWERS]
MASSIVE = ("FBK-MT/Speech-MASSIVE", "ff792febc16187a21e5bca38fb02a55daf91dc05")
# Level of the speech in dBFS, and how far the room is below it in dB.
SIMULATED = {"headset": (-30, 30), "laptop": (-42, 20), "telephone": (-30, 20), "far": (-45, 12)}
CONVERSATIONS = {"ami-headset": AMI_HEADSET, "ami-table": AMI_TABLE, "edacc": EDACC}
NEW_PER_SOUND = 110  # the first 50 of each kind and the first 60 of each word chose the limit
CLIPS = 110  # of words and of sounds, per microphone
LIMITS = (0.0, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01)
Row = dict[str, Any]


def evenly(items: list[Any], wanted: int) -> list[Any]:
    count = min(len(items), wanted)
    return [items[number * len(items) // count] for number in range(count)]


def telephone(audio: Audio) -> Audio:
    """300 to 3400 Hz, 8 kHz and the 8-bit mu-law steps of a call or an old Bluetooth headset."""
    narrow = resample(audio, RATE, 8_000)
    spectrum = np.fft.rfft(narrow)
    frequency = np.fft.rfftfreq(narrow.size, 1 / 8_000)
    spectrum[(frequency < 300) | (frequency > 3400)] = 0
    signal = np.clip(np.fft.irfft(spectrum, narrow.size), -1, 1)
    coded = np.sign(signal) * np.log1p(255 * np.abs(signal)) / np.log(256)
    coded = np.round(coded * 127) / 127
    decoded = np.sign(coded) * (np.power(256.0, np.abs(coded)) - 1) / 255
    return resample(decoded.astype(np.float32), 8_000, RATE)[: audio.size]


def through(
    microphone: str, sound: Audio, louder: float, number: int, library: AcousticLibrary
) -> Audio:
    """A sound of ``louder`` dB relative to speech, somewhere in 8 s of a room."""
    level, distance = SIMULATED[microphone]
    rng = np.random.default_rng([41, number])
    size = round(SECONDS * RATE)
    if microphone == "far":
        responses = library.rooms[number % len(library.rooms)]
        response = library.read(responses[number % len(responses)])
        sound = add_room(np.pad(sound, (0, RATE // 2)), response)  # it fades after the end
    audio = room(library, 2000 + number, level - distance, size)
    at = int(rng.integers(RATE, size - RATE - sound.size))
    audio[at : at + sound.size] += scaled(sound, level + louder)
    return recorded(telephone(audio) if microphone == "telephone" else audio)


def simulated(language: Language, microphone: str, library: AcousticLibrary) -> Iterator[Row]:
    seen: dict[str, int] = defaultdict(int)
    words = []
    for answer in corpus_words(language.value):
        seen[answer.word] += 1
        if seen[answer.word] > PER_WORD:
            words.append(answer)
    for number, answer in enumerate(evenly(words, CLIPS)):
        audio = through(microphone, answer.audio, 0.0, number, library)
        yield {"kind": "word", "said": answer.word, "audio": audio}
    for number, (name, sound) in enumerate(everyday_sounds(NEW_PER_SOUND)):
        seen[name] += 1
        loud = np.flatnonzero(np.abs(sound) > 0.1 * np.abs(sound).max())
        if seen[name] <= PER_SOUND or not loud.size:
            continue
        start = max(0, int(loud[0]) - RATE // 10)
        part = sound[start : start + round(SOUND_SECONDS * RATE)]
        # From as loud as speech down to the loudness of the room.
        quieter = float(np.random.default_rng([43, number]).uniform(0, SIMULATED[microphone][1]))
        audio = through(microphone, part, -quieter, number, library)
        yield {"kind": "sound", "said": "", "name": name, "audio": audio}


def real(language: Language, microphone: str) -> Iterator[Row]:
    if microphone in CONVERSATIONS:
        source = CONVERSATIONS[microphone]
        for sample in iter_conversation_samples(source, download_conversations(source)):
            if sample.duration_seconds < 2:
                yield {"kind": "word", "said": sample.raw_transcription, "audio": sample.audio}
        return
    repository, revision = MASSIVE
    path = hf_hub_download(
        repository,
        "pl-PL/validation-00000-of-00002.parquet",
        repo_type="dataset",
        revision=revision,
    )
    columns = ["audio", "utt", "is_validated"]
    for batch in pq.ParquetFile(path).iter_batches(32, columns=columns):
        for row in batch.to_pylist():
            if row["is_validated"] and len(row["utt"].split()) <= 3:
                audio = read_recording(row["audio"]["bytes"], AudioLimits(max_seconds=60))
                yield {"kind": "word", "said": row["utt"], "audio": audio}


def texts(code: str, microphone: str, output: Path) -> None:
    language = Language(code)
    detector = SileroDetector.load(SETTINGS)
    if microphone in SIMULATED:
        clips = simulated(language, microphone, load_acoustics())
    else:
        clips = real(language, microphone)
    passed: dict[str, int] = defaultdict(int)
    kept: dict[str, list[Row]] = defaultdict(list)
    for row in clips:
        passed[row["kind"]] += 1
        pieces = find_speech(detector, row["audio"])
        if is_short(pieces, SETTINGS):
            kept[row["kind"]].append(row | {"pieces": pieces})
    print({kind: (count, len(kept[kind])) for kind, count in passed.items()}, "all, short speech")
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None)
    more = round(SETTINGS.confirm_padding_seconds * RATE)
    rows = []
    for kind, found in kept.items():
        for row in evenly(found, CLIPS):
            audio, pieces = row.pop("audio"), row.pop("pieces")
            written = []
            for wider in (0, more):
                heard = [audio[max(0, p.start - wider) : p.end + wider] for p in pieces]
                written.append(" ".join(h.text for h in model.recognize(heard, language)))
            first, second = (normalize(text, language) for text in written)
            said = normalize(row["said"], language)
            rows.append(
                {
                    "language": code,
                    "microphone": microphone,
                    "kind": kind,
                    "name": row.get("name", ""),
                    "clips": passed[kind],
                    "short": len(found),
                    "probability": round(max(p.probability for p in pieces), 4),
                    "text": bool(first),
                    "right": bool(said) and first == said,
                    "same": first == second,
                    # What was written for a sound is no personal data; for people, only numbers.
                    "written": written if kind == "sound" else None,
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def compare(folder: Path, output: Path) -> None:
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for path in sorted(folder.rglob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            groups[row["language"], row["microphone"]].append(row)
            if row["microphone"] in SIMULATED:
                groups[row["language"], "all simulated"].append(row)
    results = []
    for (language, microphone), rows in groups.items():
        words = [r for r in rows if r["kind"] == "word"]
        sounds = [r for r in rows if r["kind"] == "sound"]
        for limit in LIMITS:

            def shown(row: Row, limit: float = limit) -> bool:
                return bool(row["text"]) and (row["probability"] >= limit or row["same"])

            result = {
                "language": language,
                "microphone": microphone,
                "limit": limit,
                "words": len(words),
                "right": sum(r["right"] and shown(r) for r in words),
                "wrong": sum(not r["right"] and shown(r) for r in words),
                "words_heard_twice": sum(r["probability"] < limit for r in words),
                "sounds": len(sounds),
                "invented": sum(shown(r) for r in sounds),
                "sounds_heard_twice": sum(r["probability"] < limit for r in sounds),
            }
            results.append(result)
            print("RESULT", *result.values(), sep=" | ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "texts":
        texts(rest[0], rest[1], Path(rest[2]))
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
