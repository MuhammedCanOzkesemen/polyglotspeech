"""Bitig in 8 bits, small models, and both together, on data that none of them was tuned on.

FLEURS validation was used to tune seda, so it cannot decide here. This study uses

- ThinkVoice-Santral (CC BY 4.0): customers in role-played phone calls, published in December
  2026, after all models. Its only split is called "test"; it is not one of our final tests.
- the Turkish validation split of Speech-MASSIVE (CC BY-NC-SA 4.0): commands to an assistant, read
  by 71 people with their own microphones. Only for this non-commercial evaluation; nothing of it
  is stored except numbers and the texts of the models in the artifact of the run.
- everyday sounds without speech that no earlier study here has used

Every clip goes through the voice detector of the product first.

    python scripts/turkish_hybrid_study.py texts SYSTEM speech|sounds SHARD SHARDS REPORT.jsonl
    python scripts/turkish_hybrid_study.py compare FOLDER SUMMARY.json
    python scripts/turkish_hybrid_study.py speed SYSTEM REPORT.json
"""

from __future__ import annotations

import json
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from silence_study import (
    PER_SOUND,
    RATE,
    SECONDS,
    SOUND_SECONDS,
    everyday_sounds,
    recorded,
    room,
    scaled,
)
from turkish_latency_study import seda

from polyglotspeech.asr.engines import (
    CTRANSLATE2,
    INT8,
    CTranslate2Transcriber,
    EngineFiles,
    load_engine,
)
from polyglotspeech.asr.small import load_small
from polyglotspeech.asr.whisper import WHISPER_MODELS, ModelSpec, Recognizer
from polyglotspeech.data import load_acoustics
from polyglotspeech.eval.metrics import char_errors, word_errors
from polyglotspeech.eval.robustness import Audio
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.pipeline.speech import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    find_speech,
    is_short,
)
from polyglotspeech.text import normalize

TURKISH = Language.TURKISH
SANTRAL = ("ThinkVoiceAI/ThinkVoice-Santral", "ea51908e5fd5c9a35b16aa8cfac809e7fea379bd")
MASSIVE = ("FBK-MT/Speech-MASSIVE", "ff792febc16187a21e5bca38fb02a55daf91dc05")
# Whisper large-v3-turbo tuned for Turkish, Apache 2.0.
TURBO = ModelSpec("darkem0/whisperturbo-fp", "46812c165efd2ebcff811fe5aab7e68bba1a52ea")
TODAY = "bitig-fp32"  # the product
SANTRAL_CLIPS, MASSIVE_CLIPS, SOUNDS = 520, 360, 150
NEW_PER_SOUND = 110  # the first 50 of each kind were used before
SETTINGS = DETECTION_SETTINGS[DetectionMode.ANSWERS]
LIMITS = AudioLimits(max_seconds=60)
Row = dict[str, Any]


def evenly(count: int, wanted: int) -> list[int]:
    return [number * count // wanted for number in range(min(count, wanted))]


def santral(wanted: int) -> Iterator[tuple[Row, Callable[[], Audio]]]:
    repository, revision = SANTRAL
    listing = hf_hub_download(
        repository, "data/test/metadata.jsonl", repo_type="dataset", revision=revision
    )
    lines = Path(listing).read_text("utf-8").splitlines()
    rows = sorted((json.loads(line) for line in lines), key=lambda row: str(row["segment_id"]))
    rows = [row for row in rows if row["duration"] <= 30]

    def read(name: str) -> Audio:
        path = hf_hub_download(
            repository, f"data/test/{name}", repo_type="dataset", revision=revision
        )
        return read_recording(Path(path).read_bytes(), LIMITS)

    for number in evenly(len(rows), wanted):
        row = rows[number]
        special = row["has_number"] or row["has_spelling"] or row["has_email"]
        yield (
            {
                "set": "phone",
                "group": row["call_id"],
                "part": row["condition"],
                "special": special,
                "reference": row["text"],
            },
            partial(read, row["file_name"]),
        )


def massive(wanted: int) -> Iterator[tuple[Row, Callable[[], Audio]]]:
    repository, revision = MASSIVE
    speakers: dict[str, int] = {}
    kept = []
    for part in range(2):
        path = hf_hub_download(
            repository,
            f"tr-TR/validation-{part:05d}-of-00002.parquet",
            repo_type="dataset",
            revision=revision,
        )
        columns = ["audio", "utt", "speaker_id", "is_validated", "is_transcript_reported"]
        for batch in pq.ParquetFile(path).iter_batches(32, columns=columns):
            for row in batch.to_pylist():
                if row["is_validated"] and not row["is_transcript_reported"]:
                    # The identifiers belong to people: only a running number leaves this function.
                    speaker = speakers.setdefault(row["speaker_id"], len(speakers))
                    kept.append((row["audio"]["bytes"], row["utt"], speaker))
    for number in evenly(len(kept), wanted):
        data, text, speaker = kept[number]
        yield (
            {
                "set": "commands",
                "group": f"speaker {speaker}",
                "part": "",
                "special": any(c.isdigit() for c in text),
                "reference": text,
            },
            partial(read_recording, data, LIMITS),
        )


def sounds(wanted: int, detector: SileroDetector) -> Iterator[tuple[Row, Callable[[], Audio]]]:
    """New sounds in a quiet room, only those that the detector takes for speech."""
    library = load_acoustics()
    size = round(SECONDS * RATE)
    seen: dict[str, int] = defaultdict(int)
    passing = []
    for number, (name, sound) in enumerate(everyday_sounds(NEW_PER_SOUND)):
        seen[name] += 1
        loud = np.flatnonzero(np.abs(sound) > 0.1 * np.abs(sound).max())
        if seen[name] <= PER_SOUND or not loud.size:
            continue
        rng = np.random.default_rng([31, number])
        level = float(rng.uniform(-75, -55))
        start = max(0, int(loud[0]) - RATE // 10)
        part = sound[start : start + round(SOUND_SECONDS * RATE)]
        audio = room(library, 1000 + number, level, size)
        at = int(rng.integers(RATE, size - RATE - part.size))
        audio[at : at + part.size] += scaled(part, level + float(rng.uniform(10, 35)))
        audio = recorded(audio)
        if find_speech(detector, audio):
            passing.append((name, number, audio))
    print(f"{len(passing)} new sounds pass the detector")
    for index in evenly(len(passing), wanted):
        name, number, audio = passing[index]
        row = {"set": "sounds", "group": f"sound {number}", "part": name}
        yield row | {"special": False, "reference": ""}, partial(np.copy, audio)


def load(system: str) -> Recognizer | Callable[[Audio], Row]:
    if system == "bitig":
        return load_engine(CTRANSLATE2, WHISPER_MODELS["bitig-large-v1"], "cpu", INT8)
    if system == "bitig-fp32":
        return load_engine(CTRANSLATE2, WHISPER_MODELS["bitig-large-v1"], "cpu")
    if system == "turbo":
        files = EngineFiles(TURBO, "formats/ct2-int8")
        return CTranslate2Transcriber.from_pretrained(files, TURBO, "cpu", INT8)
    if system == "seda-balanced":
        return load_small("seda-v0.2")
    if system == "seda-final":
        return seda("final")
    if system not in ("kulak", "kulak-loud"):
        raise ValueError(f"unknown system: {system}")
    small = load_small("ufakzeka-kulak")
    if system == "kulak":
        return small
    # Its card asks for a gain of 8, to work around an error that sherpa-onnx 2.0 has fixed.
    return lambda audio: {"text": small.recognize([audio * np.float32(8)], TURKISH)[0].text}


def writer(system: str) -> Callable[[list[Audio]], str]:
    loaded = load(system)
    if callable(loaded):
        return lambda clips: " ".join(loaded(clip)["text"] for clip in clips).strip()
    return lambda clips: " ".join(h.text for h in loaded.recognize(clips, TURKISH)).strip()


def texts(system: str, kind: str, shard: int, shards: int, output: Path) -> None:
    detector = SileroDetector.load(SETTINGS)
    write = writer(system)
    rows = []
    if kind == "sounds":
        listing = list(sounds(SOUNDS, detector))
    else:
        listing = [*santral(SANTRAL_CLIPS), *massive(MASSIVE_CLIPS)]
    for number, (row, read) in enumerate(listing):
        if number % shards != shard:
            continue
        audio = read()
        pieces = find_speech(detector, audio)
        begin = time.perf_counter()
        text = write([audio[p.start : p.end] for p in pieces]) if pieces else ""
        row |= {
            "number": f"{kind} {number}",
            "seconds": round(audio.size / RATE, 2),
            "heard": bool(pieces),
            "short": is_short(pieces, SETTINGS),
            "text": text,
            "time": round(time.perf_counter() - begin, 2),
        }
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(f"{system}: {len(rows)} clips")


def counts(rows: list[Row]) -> dict[str, np.ndarray[Any, Any]]:
    """Per group: word errors, words, character errors, characters."""
    groups: dict[str, np.ndarray[Any, Any]] = defaultdict(lambda: np.zeros(4))
    for row in rows:
        said, written = normalize(row["reference"], TURKISH), normalize(row["text"], TURKISH)
        words, chars = word_errors(said, written), char_errors(said, written)
        groups[row["group"]] += (
            words.errors,
            words.reference_length,
            chars.errors,
            chars.reference_length,
        )
    return groups


def interval(
    ours: dict[str, np.ndarray[Any, Any]], theirs: dict[str, np.ndarray[Any, Any]]
) -> tuple[float, float]:
    """95% interval of the difference in WER, drawing whole calls or speakers."""
    names = sorted(ours)
    a, b = np.array([ours[n] for n in names]), np.array([theirs[n] for n in names])
    draws = np.random.default_rng(17).integers(len(names), size=(4000, len(names)))
    one, two = a[draws].sum(axis=1), b[draws].sum(axis=1)
    values = 100 * (one[:, 0] / one[:, 1] - two[:, 0] / two[:, 1])
    low, high = np.percentile(values, (2.5, 97.5))
    return round(float(low), 2), round(float(high), 2)


def compare(folder: Path, output: Path) -> None:
    """Files are named SYSTEM.PART.jsonl. Combinations are computed from the texts."""
    found: dict[str, dict[str, Row]] = defaultdict(dict)
    for path in folder.rglob("*.jsonl"):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            found[path.name.split(".")[0]][row["number"]] = row
    complete = set.intersection(*(set(rows) for rows in found.values()))
    print({name: len(rows) for name, rows in found.items()}, "in all:", len(complete))
    systems = {name: [rows[n] for n in sorted(complete)] for name, rows in found.items()}

    def combined(gate: str, large: str, always: bool) -> list[Row]:
        rows = []
        for small, row in zip(systems[gate], systems[large], strict=True):
            silent = not normalize(small["text"], TURKISH)
            rows.append(row | {"text": ""} if silent and (always or row["short"]) else row)
        return rows

    for large in ("bitig", "turbo"):
        for gate in ("seda-balanced", "kulak"):
            systems[f"{large} + {gate}"] = combined(gate, large, always=False)
        systems[f"{large} + seda-balanced always"] = combined("seda-balanced", large, always=True)

    # Numbers are words in the references and digits in some texts: left out for everybody.
    digits = {
        row["number"]
        for rows in systems.values()
        for row in rows
        if row["special"] or any(c.isdigit() for c in row["text"])
    }
    parts: dict[str, Callable[[Row], bool]] = {
        "phone": lambda r: r["set"] == "phone",
        "phone, difficult": lambda r: r["set"] == "phone" and r["part"] == "challenging",
        "commands": lambda r: r["set"] == "commands",
        "short": lambda r: r["short"] and r["set"] != "sounds",
        "with numbers": lambda r: r["number"] in digits and r["set"] != "sounds",
    }
    summary: Row = {"clips": len(complete), "systems": {}}
    base = {
        part: counts([r for r in systems[TODAY] if use(r) and usable(r, part, digits)])
        for part, use in parts.items()
    }
    for name, rows in systems.items():
        result: Row = {}
        for part, use in parts.items():
            chosen = [r for r in rows if use(r) and usable(r, part, digits)]
            groups = counts(chosen)
            total = sum(groups.values(), np.zeros(4))
            result[part] = {
                "clips": len(chosen),
                "wer": round(100 * total[0] / total[1], 2),
                "cer": round(100 * total[2] / total[3], 2),
                "wer_minus_today": interval(groups, base[part]),
                "exact": sum(
                    normalize(r["reference"], TURKISH) == normalize(r["text"], TURKISH)
                    for r in chosen
                ),
                "empty": sum(not normalize(r["text"], TURKISH) for r in chosen),
            }
        silent = [r for r in rows if r["set"] == "sounds"]
        for part, chosen in {
            "sounds": silent,
            "short sounds": [r for r in silent if r["short"]],
        }.items():
            written = [normalize(r["text"], TURKISH).split() for r in chosen]
            result[part] = {
                "clips": len(chosen),
                "with_text": sum(bool(words) for words in written),
                "words": sum(len(words) for words in written),
            }
        summary["systems"][name] = result
        for part, values in result.items():
            print(f"RESULT {name} | {part} | {values}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def usable(row: Row, part: str, digits: set[str]) -> bool:
    return part == "with numbers" or row["number"] not in digits


def speed(system: str, output: Path) -> None:
    """Waiting time and memory of one system in its own process, after one warm-up."""
    detector = SileroDetector.load(SETTINGS)
    clips = []
    for _, read in santral(400):
        audio = read()
        pieces = find_speech(detector, audio)
        if pieces:
            clips.append(([audio[p.start : p.end] for p in pieces], is_short(pieces, SETTINGS)))

    def long(low: float, high: float) -> list[tuple[list[Audio], bool]]:
        return [c for c in clips if not c[1] and low <= sum(p.size for p in c[0]) / RATE < high]

    groups = {
        "short": [c for c in clips if c[1]][:5],
        "3 to 6 s": long(3, 6)[:5],
        "10 to 20 s": long(10, 20)[:4],
    }
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    begin = time.perf_counter()
    gate_name, _, large = system.rpartition("+")
    gate = writer(gate_name) if gate_name else None
    write = writer(large)
    loading = time.perf_counter() - begin
    write(groups["short"][0][0])
    result: Row = {"system": system, "loading": round(loading, 1)}
    for name, chosen in groups.items():
        times = []
        for pieces, short in chosen:
            begin = time.perf_counter()
            if gate and short:
                gate(pieces)
            write(pieces)
            times.append(time.perf_counter() - begin)
        result[name] = {"median": round(median(times), 2), "longest": round(max(times), 2)}
    if gate:
        begin = time.perf_counter()
        gate(groups["short"][0][0])
        result["a rejected sound"] = round(time.perf_counter() - begin, 2)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result |= {"peak_gb": round(peak / 1e6, 2), "before_loading_gb": round(before / 1e6, 2)}
    print("SPEED", json.dumps(result), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "texts":
        texts(rest[0], rest[1], int(rest[2]), int(rest[3]), Path(rest[4]))
    elif task == "compare":
        compare(Path(rest[0]), Path(rest[1]))
    else:
        speed(rest[0], Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
