"""Is the limit of 0.98 for "unclear" speech right for other microphones as well?

A short sound below this probability is transcribed twice, and only a repeated text is shown
(docs/silence.md). The limit was chosen on one set of recordings. Here, other words and other
sounds are recorded by simulated microphones, and real ones are added: headsets and a table
microphone in meetings (AMI), and people's own microphones at home (EdAcc, and the Polish
validation split of Speech-MASSIVE, CC BY-NC-SA 4.0: only for this non-commercial evaluation).

Every clip is transcribed twice, whatever its probability, so every limit can be compared.
``gate`` asks another model whether it hears words in the same clips: Parakeet v3 of NVIDIA (CC BY
4.0), a transducer that may write nothing.

``tag`` asks a classifier of sounds instead: CED (Apache 2.0) gives probabilities for the 527
classes of AudioSet, among them speech, cough and typing. It knows no language. Its limit is
chosen on the words and sounds of the earlier study ("choose") and confirmed on others ("check").

    python scripts/microphone_study.py texts pl|en MICROPHONE REPORT.jsonl
    python scripts/microphone_study.py gate pl|en MICROPHONE,... REPORT.jsonl
    python scripts/microphone_study.py tag tiny|small|base pl|en MICROPHONE,... REPORT.jsonl
    python scripts/microphone_study.py fit FOLDER
    python scripts/microphone_study.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from short_answers_study import Answer, corpus_words
from silence_study import (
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
from polyglotspeech.asr.engines import TRANSFORMERS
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
from polyglotspeech.pipeline.soundcheck import features
from polyglotspeech.pipeline.speech import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    at_level,
    find_speech,
    is_short,
)
from polyglotspeech.text import normalize

SETTINGS = DETECTION_SETTINGS[DetectionMode.ANSWERS]
MASSIVE = ("FBK-MT/Speech-MASSIVE", "ff792febc16187a21e5bca38fb02a55daf91dc05")
PARAKEET = (
    "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    "1b9656b62082e659d631466eedad15e7fa75b2e0",
)
CED = {
    "tiny": (
        "k2-fsa/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19",
        "efe3a5cfad74e56598d855d055006903adc00e38",
    ),
    "small": (
        "k2-fsa/sherpa-onnx-ced-small-audio-tagging-2024-04-19",
        "afbf166bdf847d68f2adfe0c358be20d704c2289",
    ),
    "base": (
        "k2-fsa/sherpa-onnx-ced-base-audio-tagging-2024-04-19",
        "6c64f5ae637788ad51e138fdaaa4a49686b4eb91",
    ),
}
KEEP = 0.98  # of the short words that the detector hears, before any other loss
LEVEL = -20.0  # dBFS: the classifier hears every clip equally loud, as the detector does
# Level of the speech in dBFS, and how far the room is below it in dB.
SIMULATED = {"headset": (-30, 30), "laptop": (-42, 20), "telephone": (-30, 20), "far": (-45, 12)}
CONVERSATIONS = {"ami-headset": AMI_HEADSET, "ami-table": AMI_TABLE, "edacc": EDACC}
NEW_PER_SOUND = 60
CLIPS = 110  # of words and of sounds, per microphone
LIMITS = (0.0, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01)
Row = dict[str, Any]


@cache
def cached_words(language: str) -> list[Answer]:
    return corpus_words(language)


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


def simulated(
    language: Language, microphone: str, library: AcousticLibrary, earlier: bool = False
) -> Iterator[Row]:
    """Words and sounds that did not choose the limit of 0.98, or with ``earlier`` the others."""
    seen: dict[str, int] = defaultdict(int)
    words = []
    for answer in cached_words(language.value):
        seen[answer.word] += 1
        if (seen[answer.word] <= PER_WORD) == earlier:
            words.append(answer)
    for number, answer in enumerate(evenly(words, CLIPS)):
        audio = through(microphone, answer.audio, 0.0, number, library)
        yield {"kind": "word", "said": answer.word, "audio": audio}
    for number, (name, sound) in enumerate(everyday_sounds(NEW_PER_SOUND, unused=not earlier)):
        loud = np.flatnonzero(np.abs(sound) > 0.1 * np.abs(sound).max())
        if not loud.size:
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


def short_clips(
    language: Language, microphone: str, earlier: bool = False
) -> tuple[dict[str, int], dict[str, list[Row]]]:
    """How many clips there are of each kind, and those with short speech, always the same."""
    detector = SileroDetector.load(SETTINGS)
    if microphone in SIMULATED:
        clips = simulated(language, microphone, load_acoustics(), earlier)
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
    return passed, kept


def gate(code: str, microphones: list[str], output: Path) -> None:
    import sherpa_onnx

    language = Language(code)
    repository, revision = PARAKEET
    root = Path(snapshot_download(repository, revision=revision, ignore_patterns=["test_wavs/*"]))
    model = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(root / "tokens.txt"),
        encoder=str(root / "encoder.int8.onnx"),
        decoder=str(root / "decoder.int8.onnx"),
        joiner=str(root / "joiner.int8.onnx"),
        num_threads=4,
        model_type="nemo_transducer",
    )
    rows = []
    for microphone in microphones:
        for kind, found in short_clips(language, microphone)[1].items():
            for number, row in enumerate(evenly(found, CLIPS)):
                begin = time.perf_counter()
                written = []
                for piece in row["pieces"]:
                    stream = model.create_stream()
                    stream.accept_waveform(RATE, row["audio"][piece.start : piece.end])
                    model.decode_stream(stream)
                    written.append(stream.result.text)
                text = normalize(" ".join(written), language)
                rows.append(
                    {
                        "language": code,
                        "microphone": microphone,
                        "kind": kind,
                        "number": number,
                        "words": bool(text),
                        "right": bool(text) and text == normalize(row["said"], language),
                        "written": " ".join(written) if kind == "sound" else None,
                        "seconds": round(time.perf_counter() - begin, 3),
                    }
                )
        part = [row for row in rows if row["microphone"] == microphone]
        for kind in ("word", "sound"):
            chosen = [row["words"] for row in part if row["kind"] == kind]
            print(f"GATE {code} {microphone} {kind}: {sum(chosen)} of {len(chosen)} have words")
    print("median seconds", np.median([row["seconds"] for row in rows]))
    print("peak GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def tag(size: str, code: str, microphones: list[str], output: Path) -> None:
    import sherpa_onnx

    language = Language(code)
    repository, revision = CED[size]
    root = Path(snapshot_download(repository, revision=revision, ignore_patterns=["test_wavs/*"]))
    tagger = sherpa_onnx.AudioTagging(
        sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(
                ced=str(root / "model.int8.onnx"), num_threads=1
            ),
            labels=str(root / "class_labels_indices.csv"),
            top_k=527,
        )
    )

    def classes(audio: Audio) -> dict[str, float]:
        stream = tagger.create_stream()
        # Shorter clips than one patch of the network are an error.
        audio = np.pad(audio, (0, max(0, RATE // 4 - audio.size)))
        stream.accept_waveform(RATE, audio)
        return {e.name: round(e.prob, 4) for e in tagger.compute(stream) if e.prob >= 0.001}

    rows = []
    for microphone, earlier in product(microphones, (True, False)):
        if earlier and microphone not in SIMULATED:
            continue
        for kind, found in short_clips(language, microphone, earlier)[1].items():
            for number, row in enumerate(evenly(found, CLIPS)):
                audio, pieces = row["audio"], row["pieces"]
                longest = max(pieces, key=lambda p: p.speech_seconds)
                begin = time.perf_counter()
                alone = classes(at_level(audio[longest.start : longest.end], LEVEL))
                seconds = time.perf_counter() - begin
                start, end = max(0, longest.start - RATE), longest.end + RATE
                rows.append(
                    {
                        "language": code,
                        "microphone": microphone,
                        "set": "choose" if earlier else "check",
                        "kind": kind,
                        "number": number,
                        "name": row.get("name", ""),
                        "probability": round(max(p.probability for p in pieces), 4),
                        "speech_seconds": round(longest.speech_seconds, 2),
                        "alone": alone,
                        "around": classes(at_level(audio[start:end], LEVEL)),
                        "seconds": round(seconds, 4),
                    }
                )
    for microphone, name, kind in product(microphones, ("choose", "check"), ("word", "sound")):
        part = [
            row["alone"].get("Speech", 0.0)
            for row in rows
            if (row["microphone"], row["set"], row["kind"]) == (microphone, name, kind)
        ]
        if part:
            values = np.percentile(part, (5, 25, 50, 75, 95)).round(3).tolist()
            print(f"TAG {size} {code} {microphone} {name} {kind} {len(part)}: speech {values}")
    print("median seconds", np.median([row["seconds"] for row in rows]))
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def fit(folder: Path) -> None:
    """Weights and limit of the sound check, from the clips to choose with, in both languages."""
    rows = [
        json.loads(line)
        for path in sorted(folder.rglob("*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]
    rows = [row for row in rows if row["set"] == "choose"]
    found = np.array([features(r["probability"], r["alone"], r["around"]) for r in rows])
    word = np.array([row["kind"] == "word" for row in rows])
    # Words and sounds count the same, so the constant does not depend on how many there are.
    share = np.where(word, 0.5 / word.sum(), 0.5 / (~word).sum())
    mean, scale = found.mean(axis=0), found.std(axis=0)
    inputs = np.column_stack([(found - mean) / scale, np.ones(len(rows))])
    weights = np.zeros(inputs.shape[1])
    for _ in range(5000):
        error = 1 / (1 + np.exp(-inputs @ weights)) - word
        weights -= inputs.T @ (share * error) + 0.001 * np.append(weights[:-1], 0)
    plain = weights[:-1] / scale
    constant = weights[-1] - float(plain @ mean)
    scores = found @ plain + constant
    limit = float(np.quantile(scores[word], 1 - KEEP))
    print(f"FIT {word.sum()} words, {(~word).sum()} sounds")
    print("FIT weights", plain.round(4).tolist(), "constant", round(constant, 4))
    print(f"FIT limit {limit:.4f}, sounds above it {np.mean(scores[~word] >= limit):.3f}")


def texts(code: str, microphone: str, output: Path) -> None:
    language = Language(code)
    passed, kept = short_clips(language, microphone)
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS)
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
    elif task == "gate":
        gate(rest[0], rest[1].split(","), Path(rest[2]))
    elif task == "fit":
        fit(Path(rest[0]))
    elif task == "tag":
        tag(rest[0], rest[1], rest[2].split(","), Path(rest[3]))
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
