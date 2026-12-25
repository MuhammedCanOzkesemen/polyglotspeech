"""Two repairs for short Polish commands on recordings that did not suggest them.

Rule and recordings: docs/short-commands-confirmation.md, fixed before the run. Texts stay in the
artifact of the run (Speech-MASSIVE, CC BY-NC-SA 4.0); the repository gets numbers only.

    python scripts/short_commands_confirmation.py run PART PARTS ROWS.jsonl
    python scripts/short_commands_confirmation.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from short_commands_study import RATE, SHORT_WORDS, drawn_over_speakers

SYSTEMS = ("reference", "loudness", "retry", "both")
DECIDING = ("commands", "more commands", "single words")
SILENT = ("sounds", "rooms")
USED_BEFORE = 80  # long commands of each file, in the studies of live text
SINGLE_WORDS, PER_WORD, SOUNDS_PER_CLASS, ROOMS, SENTENCES = 240, 2, 25, 40, 80
LEVEL = -20.0
MOST_NEW_TEXTS, MOST_WORSE_WER, MOST_SLOWER, WORST_SET = 2, 0.3, 1.05, -1.0
Row = dict[str, Any]
Load = Callable[[], Any]
# Set, speaker, what was said, and how to get the sound. Only the sounds of one part are decoded.
Recording = tuple[str, str, str, Load]


def evenly(items: list[Any], wanted: int) -> list[Any]:
    count = min(len(items), wanted)
    return [items[number * len(items) // count] for number in range(count)]


def without(items: list[Any], used: list[Any]) -> list[Any]:
    known = {id(item) for item in used}
    return [item for item in items if id(item) not in known]


def commands() -> Iterator[Recording]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from microphone_study import MASSIVE

    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    repository, revision = MASSIVE
    names = {
        "validation-00000-of-00002": "commands",
        "validation-00001-of-00002": "commands",
        "train_115-00000-of-00001": "more commands",
    }
    for name, group in names.items():
        path = hf_hub_download(
            repository, f"pl-PL/{name}.parquet", repo_type="dataset", revision=revision
        )
        rows = pq.read_table(path, columns=["utt", "speaker_id", "is_validated"]).to_pylist()
        sounds = pq.read_table(path, columns=["audio"]).column("audio")
        wanted = [row | {"number": n} for n, row in enumerate(rows) if row["is_validated"]]
        if group == "commands":
            wanted = [row for row in wanted if len(row["utt"].split()) > SHORT_WORDS]
            wanted = without(wanted, evenly(wanted, USED_BEFORE))

        def load(number: int, sounds: Any = sounds) -> Any:
            return read_recording(sounds[number]["bytes"].as_py(), AudioLimits(max_seconds=60))

        for row in wanted:
            yield group, row["speaker_id"], row["utt"], partial(load, row["number"])


def single_words() -> Iterator[Recording]:
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from microphone_study import through
    from short_answers_study import REPO_ID, REVISION, WORDS, without_padding

    from polyglotspeech.data import load_acoustics

    path = hf_hub_download(
        REPO_ID, "data/wav/pl/dev/audio/0.tar.gz", repo_type="dataset", revision=REVISION
    )
    found: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = unicodedata.normalize("NFC", Path(member.name).name)
            word = name.split("_common_voice_")[0]
            if word in WORDS["pl"] or len(found[word]) >= PER_WORD:
                continue
            if file := archive.extractfile(member):
                found[word].append((name, file.read()))
    clips = [(word, *clip) for word in sorted(found) for clip in found[word]]
    library = load_acoustics()

    def load(number: int, data: bytes) -> Any:
        audio, _ = sf.read(io.BytesIO(data), dtype="float32")
        microphone = "headset" if number % 2 else "laptop"
        return through(microphone, without_padding(audio), 0.0, 9000 + number, library)

    for number, (word, name, data) in enumerate(evenly(clips, SINGLE_WORDS)):
        yield "single words", name, word, partial(load, number, data)


def silent() -> Iterator[Recording]:
    """Sounds of people without words, and rooms without people."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from microphone_study import SIMULATED, through
    from reference_comparison import PER_CLASS
    from silence_study import SECONDS, SOUND_SECONDS, VOCALSOUND, room

    from polyglotspeech.data import load_acoustics
    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    library = load_acoustics()
    repository, revision = VOCALSOUND
    path = hf_hub_download(
        repository, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=revision
    )
    table = pq.read_table(path, columns=["audio", "answer"])
    places: dict[str, list[int]] = defaultdict(list)
    for number, name in enumerate(table.column("answer").to_pylist()):
        places[name].append(number)

    def sound(number: int, row: int) -> Any:
        data = table.column("audio")[row]["bytes"].as_py()
        audio = read_recording(data, AudioLimits(max_seconds=60))
        loud = np.flatnonzero(np.abs(audio) > 0.1 * np.abs(audio).max())
        start = max(0, int(loud[0]) - RATE // 10) if loud.size else 0
        microphone = "headset" if number % 2 else "laptop"
        quieter = float(np.random.default_rng([48, number]).uniform(0, SIMULATED[microphone][1]))
        clip = audio[start : start + round(SOUND_SECONDS * RATE)]
        return through(microphone, clip, -quieter, 9500 + number, library)

    chosen = []
    for found in places.values():
        left = [row for row in found if row not in set(evenly(found, PER_CLASS))]
        chosen += evenly(left, SOUNDS_PER_CLASS)
    for number, row in enumerate(chosen):
        yield "sounds", f"sound {row}", "", partial(sound, number, row)
    size = round(SECONDS * RATE)
    for number in range(ROOMS):
        level = -60.0 if number % 2 else -50.0
        yield "rooms", f"room {number}", "", partial(room, library, 9800 + number, level, size)


def sentences() -> Iterator[Recording]:
    from polyglotspeech.data import Split, download_split, iter_samples
    from polyglotspeech.languages import Language

    path = download_split(Language.POLISH, Split.VALIDATION)
    samples = list(iter_samples(path, Language.POLISH))
    for number, sample in enumerate(evenly(samples, SENTENCES)):
        yield "sentences", f"{number}", sample.raw_transcription, partial(np.asarray, sample.audio)


def run(part: int, parts: int, output: Path) -> None:
    import soundfile as sf

    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        OutputWarning,
        SileroDetector,
        SpeechPipeline,
    )
    from polyglotspeech.text import normalize

    language = Language.POLISH
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS)
    pipelines = {
        name: SpeechPipeline(
            model,
            SileroDetector.load(
                replace(
                    settings,
                    model_level_dbfs=LEVEL if name in {"loudness", "both"} else None,
                    retry_empty=name in {"retry", "both"},
                )
            ),
        )
        for name in SYSTEMS
    }
    everything = [*commands(), *single_words(), *silent(), *sentences()]
    print(len(everything), "recordings in all parts")
    rows = []
    for number, (group, speaker, said, load) in list(enumerate(everything))[part::parts]:
        file = io.BytesIO()
        sf.write(file, load(), RATE, format="WAV", subtype="PCM_16")
        data = file.getvalue()
        if not rows:
            pipelines["reference"].transcribe(data, language)  # the first call is slower
        row: Row = {"set": group, "speaker": speaker, "number": number}
        row["said"] = normalize(said, language)
        # A retry changes nothing unless the first text is empty, so it runs only then. The order
        # changes, because the second call of a recording may be faster.
        pairs = [("reference", "retry"), ("loudness", "both")]
        for name, repaired in pairs if len(rows) % 2 else pairs[::-1]:
            for system in (name, repaired):
                if system == repaired and row[name]["text"]:
                    row[repaired] = row[name]
                    continue
                result = pipelines[system].transcribe(data, language)
                row[system] = {
                    "text": normalize(result.text, language),
                    "seconds": round(result.total_seconds, 3),
                    "heard": result.speech_found,
                    "second": OutputWarning.SECOND_ATTEMPT in result.warnings,
                }
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "recordings measured")


def right(row: Row, system: str) -> bool:
    return bool(row["said"] == row[system]["text"])


def counts(rows: list[Row], system: str) -> Row:
    from polyglotspeech.eval.metrics import word_errors

    seconds = [row[system]["seconds"] for row in rows]
    result: Row = {
        "recordings": len(rows),
        "with_text": sum(bool(row[system]["text"]) for row in rows),
        "heard_but_empty": sum(row[system]["heard"] and not row[system]["text"] for row in rows),
        "second_attempts": sum(row[system]["second"] for row in rows),
        "median_seconds": round(median(seconds), 2),
        "slowest_5_percent_seconds": round(float(np.quantile(seconds, 0.95)), 2),
    }
    if words := sum(len(row["said"].split()) for row in rows):
        errors = sum(word_errors(row["said"], row[system]["text"]).errors for row in rows)
        result |= {
            "wrong_words": errors,
            "wer": round(100 * errors / words, 2),
            "right": sum(right(row, system) for row in rows),
            "won": sum(right(row, system) and not right(row, "reference") for row in rows),
            "lost": sum(right(row, "reference") and not right(row, system) for row in rows),
            "difference_in_right_percent": drawn_over_speakers(
                rows, lambda r: right(r, system) - right(r, "reference"), lambda _: 1
            ),
        }
    return result


def verdict(rows: list[Row], system: str) -> Row:
    """The rule of docs/short-commands-confirmation.md, section 3."""
    sets = {name: [row for row in rows if row["set"] == name] for name in DECIDING}
    deciding = [row for found in sets.values() for row in found]
    quiet = [row for row in rows if row["set"] in SILENT]
    read = [row for row in rows if row["set"] == "sentences"]
    ours, before = counts(deciding, system), counts(deciding, "reference")
    # Retries are compared with the first attempt of the same loudness.
    first = {"retry": "reference", "both": "loudness"}.get(system)
    added = [row for row in deciding if first and row[system]["second"] and not row[first]["text"]]
    checks = {
        "benefit": ours["difference_in_right_percent"][0] > 0,
        "no damage in a set": all(
            counts(found, system)["difference_in_right_percent"][0] >= WORST_SET
            for found in sets.values()
        ),
        "no new invented text": counts(quiet, system)["with_text"]
        <= counts(quiet, "reference")["with_text"] + MOST_NEW_TEXTS,
        "sentences": counts(read, system)["wer"]
        <= counts(read, "reference")["wer"] + MOST_WORSE_WER,
        "time": ours["median_seconds"] <= MOST_SLOWER * before["median_seconds"],
        "texts of second attempts": 2 * sum(right(row, system) for row in added) >= len(added),
    }
    harmless = all(passed for name, passed in checks.items() if name != "benefit")
    answer = "confirmed" if checks["benefit"] else "harmless, not shown"
    return {"answer": answer if harmless else "rejected", "checks": checks, "added": len(added)}


def compare(folder: Path, output: Path) -> None:
    rows = [
        json.loads(line)
        for path in sorted(folder.rglob("*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]
    groups = {"deciding": [row for row in rows if row["set"] in DECIDING]}
    for name in (*DECIDING, *SILENT, "sentences"):
        groups[name] = [row for row in rows if row["set"] == name]
    result: Row = {
        "sets": {
            name: {system: counts(found, system) for system in SYSTEMS}
            for name, found in groups.items()
        },
        "verdicts": {system: verdict(rows, system) for system in SYSTEMS[1:]},
    }
    for name, systems in result["sets"].items():
        for system, values in systems.items():
            print("RESULT", name, system, json.dumps(values), sep=" | ")
    for system, found in result["verdicts"].items():
        print("VERDICT", system, json.dumps(found), sep=" | ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "run":
        run(int(rest[0]), int(rest[1]), Path(rest[2]))
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
