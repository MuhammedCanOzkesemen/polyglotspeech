"""Why does a silent recording become a word, and which rule stops it without losing short answers?

In the voice trial, 7.6 s without speech became "And.". Our earlier silence was digital zero or
noise at a fixed level. A real one is a quiet room, often with the click of the button or a breath.
The detector hears every recording at the same loudness, so it hears such a room very loudly.

``signals`` describes what the detector finds in silent rooms and around short answers: length,
probability, level, and distance from the room. ``texts`` shows what the models write for it.
Rules are compared afterwards from the reports. Rooms, sounds and words are public recordings;
the clicks and some breaths are synthetic. A CPU is enough.

Data besides the study of short answers: FSD50K (only clips under CC0 or CC BY), VocalSound
(CC BY-SA 4.0), and FLEURS (CC BY 4.0) as a voice from far away.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from short_answers_study import WORDS, conversation_words, corpus_words

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.whisper import WHISPER_MODELS, Recognizer
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import Split, download_split, iter_samples, load_acoustics
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.eval.robustness import Audio, rms
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import DETECTION_SETTINGS, DetectionMode
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.pipeline.silero import CHUNK_SAMPLES, load_network
from polyglotspeech.pipeline.speech import SileroDetector, SpeechSettings, at_level, find_speech
from polyglotspeech.text.normalize import normalize

RATE = 16_000
SECONDS = 8.0
ROOMS = 80
ROOM_LEVELS = (-75.0, -60.0, -50.0)  # dBFS; our microphones are in this range
SPEECH_LEVELS = (-30.0, -42.0)  # our headset and our laptop
DISTANCES = (30.0, 20.0, 12.0)  # dB between speech and room
PER_WORD = 60
FSD50K = ("Fhrozen/FSD50k", "ccf1acaff12f3f4a4c10052dddafbb6d22152c9b")
VOCALSOUND = ("mteb/vocalsound", "426c4f4779901e731f0ba7157de727750325a68b")
FREE_LICENCES = ("/licenses/by/", "/publicdomain/zero/")
SOUNDS = (
    "Sigh",
    "Gasp",
    "Breathing",
    "Cough",
    "Typing",
    "Writing",
    "Tap",
    "Crumpling_and_crinkling",
)
VOICES = ("Speech", "Singing", "Music")
PER_SOUND = 50
SOUND_SECONDS = 3.0
SOUND_ROOMS = (-75.0, -60.0)
LEVEL = -20.0
GAINS = (20.0, 30.0, 40.0)  # dB, the most that a recording may be amplified
SHORT = SpeechSettings(min_speech_seconds=0.1, padding_seconds=0.0)
LONGER = SpeechSettings(min_speech_seconds=0.25, padding_seconds=0.0)
TEXTS = {"en": 60, "pl": 60, "tr": 25}  # clips per group; Bitig needs 9 s for each on a CPU


@dataclass(frozen=True)
class Clip:
    group: str
    source: int  # of the room or the word, to divide the clips into two halves
    audio: Audio
    speech: tuple[int, int] | None = None
    word: str = ""


def db(value: float) -> float:
    return round(20 * float(np.log10(max(value, 1e-7))), 1)


def scaled(audio: Audio, level: float) -> Audio:
    return (audio * (10 ** (level / 20) / max(rms(audio), 1e-9))).astype(np.float32)


def recorded(audio: Audio) -> Audio:
    """As the page sends it: 16 bits. In a very quiet room only a few steps are left."""
    return (np.round(np.clip(audio, -1, 1) * 32767) / 32767).astype(np.float32)


def room(library: AcousticLibrary, number: int, level: float, size: int) -> Audio:
    names = library.room_noises
    noise = library.read(names[number % len(names)])
    start = int(np.random.default_rng([7, number]).integers(noise.size))
    return scaled(np.resize(np.roll(noise, -start), size), level)


def click(rng: np.random.Generator) -> Audio:
    """A button goes down and up: two short, bright bursts."""
    audio = np.zeros(round(0.2 * RATE), dtype=np.float32)
    for at, size in ((0.0, 1.0), (rng.uniform(0.07, 0.13), 0.6)):
        time = np.arange(round(0.02 * RATE)) / RATE
        tone = np.sin(2 * np.pi * rng.uniform(1500, 4000) * time)
        burst = (rng.standard_normal(time.size) + 2 * tone) * np.exp(-time / 0.003)
        start = round(at * RATE)
        audio[start : start + time.size] += (size * burst).astype(np.float32)
    peak = 10 ** (rng.uniform(-40, -15) / 20)
    return (audio * peak / np.abs(audio).max()).astype(np.float32)


def breath(rng: np.random.Generator, level: float) -> Audio:
    size = round(rng.uniform(0.4, 1.0) * RATE)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    frequency = np.fft.rfftfreq(size, 1 / RATE)
    spectrum *= np.exp(-(((frequency - rng.uniform(800, 1800)) / 900) ** 2))
    shape = np.sin(np.linspace(0, np.pi, size)) ** 2
    return scaled((np.fft.irfft(spectrum, n=size) * shape).astype(np.float32), level)


def silent_rooms(library: AcousticLibrary) -> Iterator[Clip]:
    size = round(SECONDS * RATE)
    for number in range(ROOMS):
        for level in ROOM_LEVELS:
            rng = np.random.default_rng([11, number, round(-level)])
            quiet = room(library, number, level, size)
            sound = library.read(library.noises[int(rng.integers(len(library.noises)))])
            sound = sound[: round(rng.uniform(0.2, 0.8) * RATE)]
            added = {
                "room": None,
                "room and click": click(rng),
                "room and breath": breath(rng, level + rng.uniform(5, 20)),
                "room and sound": scaled(sound, level + rng.uniform(10, 30)),
            }
            for name, extra in added.items():
                audio = quiet.copy()
                if extra is not None:
                    # The click of "Stop" is near the end: the page records 0.3 s more.
                    late = size - round(0.3 * RATE) - 200 if "click" in name else None
                    at = late or int(rng.integers(RATE, size - RATE))
                    part = extra[: size - at]
                    audio[at : at + part.size] += part
                yield Clip(f"{name} {level:g}", number, recorded(audio))


def everyday_sounds(
    per_sound: int = PER_SOUND, unused: bool = False
) -> Iterator[tuple[str, Audio]]:
    """Sounds that a person makes in front of a microphone without speaking.

    ``unused`` leaves out everything that this study takes, for tests of what was chosen here.
    """
    limits = AudioLimits(max_seconds=60)
    repository, revision = FSD50K

    def fetch(name: str) -> str:
        return hf_hub_download(repository, name, repo_type="dataset", revision=revision)

    info = json.loads(Path(fetch("metadata/eval_clips_info_FSD50K.json")).read_text("utf-8"))
    with Path(fetch("labels/eval.csv")).open(encoding="utf-8") as file:
        rows = [(row["fname"], row["labels"].split(",")) for row in csv.DictReader(file)]
    rows = [
        (name, labels)
        for name, labels in rows
        if any(licence in info[name]["license"] for licence in FREE_LICENCES)
        and not any(voice in label for voice in VOICES for label in labels)
    ]
    used: set[str] = set()
    if unused:
        for sound in SOUNDS:
            names = [name for name, labels in rows if sound in labels and name not in used]
            used.update(names[: PER_SOUND + 10])  # a few of them could not be decoded
    for sound in SOUNDS:
        count = 0
        for name, labels in rows:
            if count == per_sound or sound not in labels or name in used:
                continue
            used.add(name)
            try:
                audio = read_recording(Path(fetch(f"clips/eval/{name}.wav")).read_bytes(), limits)
            except ValueError as error:
                print(f"{name}: {error}")
                continue
            count += 1
            yield sound, audio
    repository, revision = VOCALSOUND
    path = hf_hub_download(
        repository, "data/val-00000-of-00001.parquet", repo_type="dataset", revision=revision
    )
    first = PER_SOUND if unused else 0
    counts: dict[str, int] = {}
    for batch in pq.ParquetFile(path).iter_batches(32, columns=["audio", "answer"]):
        for row in batch.to_pylist():
            counts[row["answer"]] = counts.get(row["answer"], 0) + 1
            if first < counts[row["answer"]] <= first + per_sound:
                yield f"person: {row['answer']}", read_recording(row["audio"]["bytes"], limits)


def far_voices() -> Iterator[tuple[str, Audio]]:
    for language in Language:
        path = download_split(language, Split.VALIDATION)
        for sample in iter_samples(path, language, limit=PER_SOUND):
            yield "voice far away", sample.audio


def rooms_with_sounds(library: AcousticLibrary) -> Iterator[Clip]:
    size = round(SECONDS * RATE)
    for sounds, distances in ((everyday_sounds(), (10, 35)), (far_voices(), (3, 15))):
        for number, (name, sound) in enumerate(sounds):
            loud = np.flatnonzero(np.abs(sound) > 0.1 * np.abs(sound).max())
            if not loud.size:
                continue
            start = max(0, int(loud[0]) - RATE // 10)
            part = sound[start : start + round(SOUND_SECONDS * RATE)]
            for level in SOUND_ROOMS:
                rng = np.random.default_rng([19, number, round(-level)])
                audio = room(library, number, level, size)
                at = int(rng.integers(RATE, size - RATE - part.size))
                distance = float(rng.uniform(*distances))
                audio[at : at + part.size] += scaled(part, level + distance)
                yield Clip(f"{name} {level:g}", number, recorded(audio))


def answers(name: str, library: AcousticLibrary) -> Iterator[Clip]:
    found = corpus_words(name) if name in WORDS else conversation_words(name)
    count: dict[str, int] = {}
    kept = []
    for answer in found:
        key = answer.word if name in WORDS else ""
        count[key] = count.get(key, 0) + 1
        if count[key] <= (PER_WORD if name in WORDS else 200):
            kept.append(answer)
    size = round(SECONDS * RATE)
    for number, answer in enumerate(kept):
        for level in SPEECH_LEVELS:
            for distance in DISTANCES:
                rng = np.random.default_rng([13, number, round(-level), round(distance)])
                audio = room(library, number, level - distance, size)
                at = int(rng.integers(RATE, size - RATE - answer.audio.size))
                audio[at : at + answer.audio.size] += scaled(answer.audio, level)
                if number % 2:
                    noise = click(rng)
                    late = size - round(0.3 * RATE) - 200
                    audio[late : late + noise.size] += noise[: size - late]
                yield Clip(
                    f"speech {level:g}, room {distance:g} below",
                    number,
                    recorded(audio),
                    (at, at + answer.audio.size),
                    answer.word,
                )


def describe(audio: Audio, network: Any) -> dict[str, Any]:
    """Everything a rule could look at. Segments are without padding."""

    def find(heard: Audio, settings: SpeechSettings) -> tuple[list[Any], list[float]]:
        probabilities = network(heard)
        return SileroDetector(lambda _: probabilities, settings).detect(heard), probabilities

    levelled = at_level(audio, LEVEL)
    segments, probabilities = find(levelled, SHORT)
    size = audio.size // CHUNK_SAMPLES
    frames = np.array(
        [rms(audio[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES]) for i in range(size)]
    )
    outside = np.ones(size, dtype=bool)
    margin = round(0.3 * RATE / CHUNK_SAMPLES)
    for s in segments:
        first, last = s.start // CHUNK_SAMPLES, s.end // CHUNK_SAMPLES
        outside[max(0, first - margin) : last + margin + 1] = False
    background = float(np.median(frames[outside])) if outside.any() else float(frames.min())
    gain = 20 * np.log10(max(rms(levelled), 1e-9) / max(rms(audio), 1e-9))
    limited = {}
    for most in GAINS:
        amplified = (audio * 10 ** (min(gain, most) / 20)).astype(np.float32)
        limited[f"{most:g}"] = bool(find(amplified, SHORT)[0])
    return {
        "gain": round(float(gain), 1),
        "background": db(background),
        "longer": bool(SileroDetector(lambda _: probabilities, LONGER).detect(levelled)),
        "raw": bool(find(audio, SHORT)[0]),
        "limited": limited,
        "segments": [
            {
                "start": round(s.start / RATE, 2),
                "seconds": round(s.seconds, 3),
                "highest": round(max(part), 3),
                "mean": round(sum(part) / len(part), 3),
                "level": db(rms(audio[s.start : s.end])),
                "loudest": db(float(frames[s.start // CHUNK_SAMPLES : max_frame(s)].max())),
            }
            for s in segments
            if (part := probabilities[s.start // CHUNK_SAMPLES : max_frame(s)])
            and s.start // CHUNK_SAMPLES < size
        ],
    }


def max_frame(segment: Any) -> int:
    return max(segment.end // CHUNK_SAMPLES, segment.start // CHUNK_SAMPLES + 1)


def signals(name: str, library: AcousticLibrary) -> list[dict[str, Any]]:
    network = load_network()
    if name == "rooms":
        clips = silent_rooms(library)
    elif name == "sounds":
        clips = rooms_with_sounds(library)
    else:
        clips = answers(name, library)
    rows = []
    for clip in clips:
        speech = [round(x / RATE, 2) for x in clip.speech] if clip.speech else None
        head = {"group": clip.group, "source": clip.source, "word": clip.word, "speech": speech}
        rows.append(head | describe(clip.audio, network))
    groups: dict[str, list[bool]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(bool(row["segments"]))
    for group, opened in groups.items():
        print(f"{name} | {group} | heard {sum(opened)} of {len(opened)}")
    return rows


def texts(name: str, library: AcousticLibrary) -> list[dict[str, Any]]:
    """What the models write for silent rooms that pass, and for answers, with two paddings."""
    language = Language(name)
    turkish = language is Language.TURKISH
    model = WHISPER_MODELS["bitig-large-v1"] if turkish else COHERE_MODELS["cohere-transcribe-2"]
    engine = "ctranslate2" if turkish else "transformers"
    recognizer: Recognizer = _load_transcriber(None, None, model, None, engine)
    network = load_network()
    detector = SileroDetector(network, DETECTION_SETTINGS[DetectionMode.ANSWERS])
    silent = [
        clip
        for clips in (silent_rooms(library), rooms_with_sounds(library))
        for clip in clips
        if "voice" not in clip.group and find_speech(detector, clip.audio)
    ]
    print(f"{len(silent)} recordings without speech pass")
    order = np.random.default_rng(17).permutation(len(silent))[: TEXTS[name]]
    # The laptop with a room 20 dB below: the harder of our two microphones.
    group = f"speech {SPEECH_LEVELS[1]:g}, room {DISTANCES[1]:g} below"
    spoken = [clip for clip in answers(name, library) if clip.group == group]
    chosen = [silent[i] for i in order] + spoken[:: max(1, len(spoken) // TEXTS[name])]
    rows = []
    for clip in chosen:
        pieces = find_speech(detector, clip.audio)
        results = []
        for wider in (0, round(0.3 * RATE)):
            heard = [clip.audio[max(0, p.start - wider) : p.end + wider] for p in pieces]
            hypotheses = recognizer.recognize(heard, language) if heard else []
            results.append(
                {
                    "text": " ".join(h.text for h in hypotheses).strip(),
                    "confidence": min((h.confidence or 0.0 for h in hypotheses), default=None),
                }
            )
        right = normalize(results[0]["text"], language) == normalize(clip.word, language)
        row = {
            "group": clip.group,
            "source": clip.source,
            "word": clip.word,
            "right": right if clip.word else None,
            "first": results[0],
            "wider": results[1],
        }
        rows.append(row | describe(clip.audio, network))
        values = [value for result in results for value in result.values()]
        print(clip.group, clip.word or "-", *values, sep=" | ", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["signals", "texts"])
    parser.add_argument("name", choices=["rooms", "sounds", *WORDS, "ami-table", "edacc"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    library = load_acoustics()
    print(f"{len(library.room_noises)} room recordings, {len(library.noises)} sounds")
    rows = (signals if args.task == "signals" else texts)(args.name, library)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    args.output.write_text("".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
