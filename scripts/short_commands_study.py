"""Short Polish commands through the product: how many are right, and what kind are the mistakes?

Method, classes and decision rule: docs/short-commands.md, fixed before the run. The texts stay in
the artifact of the run (Speech-MASSIVE, CC BY-NC-SA 4.0); the repository gets numbers only.

    python scripts/short_commands_study.py run PART PARTS ROWS.jsonl
    python scripts/short_commands_study.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

SHORT_WORDS = 3
VARIANTS = ("product", "whole", "speech only", "louder")
RATE = 16_000
Row = dict[str, Any]

# One letter for each sound, so that a distance counts sounds.
_SOUNDS = (
    ("ch", "h"),
    ("dzi", "Ći"),
    ("dź", "Ć"),
    ("dż", "Č"),
    ("dz", "D"),
    ("rz", "ż"),
    ("sz", "š"),
    ("cz", "č"),
    ("ó", "u"),
    ("x", "ks"),
    ("v", "w"),
    ("qu", "kw"),
    ("q", "k"),
)
_VOICELESS = str.maketrans("bdgwzżźĆČD", "ptkfsšśćčc")


def sounds(text: str) -> str:
    """Roughly how a normalised Polish text sounds, without the spaces."""
    words = []
    for word in text.split():
        for letters, sound in _SOUNDS:
            word = word.replace(letters, sound)
        word = re.sub(r"ę$", "e", word)
        word = re.sub(r"(.)\1+", r"\1", word)
        words.append(word[:-1] + word[-1:].translate(_VOICELESS))
    return "".join(words)


def distance(first: str, second: str) -> int:
    row = list(range(len(second) + 1))
    for number, left in enumerate(first, start=1):
        above, row[0] = row[0], number
        for place, right in enumerate(second, start=1):
            above, row[place] = (
                row[place],
                min(row[place] + 1, row[place - 1] + 1, above + (left != right)),
            )
    return row[-1]


def mistakes(said: str, written: str) -> list[tuple[str, str, int]]:
    """Places that differ, with the words of both sides and the number of word errors."""
    import jiwer

    if not written:
        return [(said, "", len(said.split()))]
    first, second = said.split(), written.split()
    found: list[tuple[int, int, int, int]] = []
    for part in jiwer.process_words(said, written).alignments[0]:
        if part.type == "equal":
            continue
        place = (part.ref_start_idx, part.ref_end_idx, part.hyp_start_idx, part.hyp_end_idx)
        if found and found[-1][1] == place[0] and found[-1][3] == place[2]:
            place = (found[-1][0], place[1], found.pop()[2], place[3])  # neighbours belong together
        found.append(place)
    return [
        (" ".join(first[a:b]), " ".join(second[c:d]), max(b - a, d - c)) for a, b, c, d in found
    ]


def sort_by_rule(said: str, written: str) -> str:
    """Classes 2, 4, 5 and 6 of docs/short-commands.md. Data and names need a reader."""
    if not written:
        return "nothing written" if said else "other"
    first, second = sounds(said), sounds(written)
    if first == second:
        return "same sound"
    same = 0
    while same < min(len(first), len(second)) and first[same] == second[same]:
        same += 1
    ending = same >= max(3, 0.6 * max(len(first), len(second)))
    return "one sound" if distance(first, second) == 1 or ending else "other"


def commands() -> list[Row]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from microphone_study import MASSIVE

    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    repository, revision = MASSIVE
    found = []
    for part in range(2):
        path = hf_hub_download(
            repository,
            f"pl-PL/validation-0000{part}-of-00002.parquet",
            repo_type="dataset",
            revision=revision,
        )
        number = 0
        columns = ["audio", "utt", "speaker_id", "is_validated"]
        for batch in pq.ParquetFile(path).iter_batches(32, columns=columns):
            for row in batch.to_pylist():
                if row["is_validated"] and len(row["utt"].split()) <= SHORT_WORDS:
                    audio = read_recording(row["audio"]["bytes"], AudioLimits(max_seconds=60))
                    found.append(
                        {"name": f"{part}-{number}", "speaker": row["speaker_id"]}
                        | {"said": row["utt"], "audio": audio}
                    )
                number += 1
    return found


def run(part: int, parts: int, output: Path) -> None:
    import soundfile as sf

    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SpeechPipeline,
    )
    from polyglotspeech.pipeline.speech import at_level
    from polyglotspeech.text import normalize

    def encoded(audio: Any) -> bytes:
        file = io.BytesIO()
        sf.write(file, audio, RATE, format="WAV", subtype="PCM_16")
        return file.getvalue()

    language = Language.POLISH
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    model = _load_transcriber("cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS)
    product = SpeechPipeline(model, SileroDetector.load(settings))
    # Every speech is "short", so the model never gets the silence around it.
    speech_only = SpeechPipeline(model, SileroDetector.load(replace(settings, short_seconds=60.0)))
    rows = []
    for command in commands()[part::parts]:
        audio = command.pop("audio")
        results = {
            "product": product.transcribe(encoded(audio), language),
            "speech only": speech_only.transcribe(encoded(audio), language),
            "louder": product.transcribe(encoded(at_level(audio, -20.0)), language),
        }
        heard = results["product"]
        texts = {name: result.text for name, result in results.items()}
        texts["whole"] = model.transcribe([audio], language)[0]
        row = command | {"said": normalize(command["said"], language)}
        row |= {"seconds": audio.size / RATE, "speech": heard.speech_seconds}
        row |= {"loudness": float(20 * np.log10(max(1e-6, np.sqrt(np.mean(audio**2)))))}
        row |= {"heard": heard.speech_found, "warnings": [w.value for w in heard.warnings]}
        rows.append(row | {"texts": {name: normalize(t, language) for name, t in texts.items()}})
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "commands")


def drawn_over_speakers(rows: list[Row], value: Any, size: Any) -> list[float]:
    """95% interval of a ratio in percent."""
    groups: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        groups[row["speaker"]][0] += value(row)
        groups[row["speaker"]][1] += size(row)
    table = np.array(list(groups.values()))
    order = np.random.default_rng(23).integers(len(table), size=(4000, len(table)))
    sums = table[order].sum(axis=1)
    return [
        round(float(x), 1) for x in np.quantile(100 * sums[:, 0] / sums[:, 1], [0.025, 0.975])
    ]


def compare(folder: Path, output: Path) -> None:
    rows = [
        json.loads(line)
        for path in sorted(folder.rglob("*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]

    def errors(row: Row, name: str) -> int:
        return sum(count for *_, count in mistakes(row["said"], row["texts"][name]))

    def right(row: Row, name: str) -> bool:
        return bool(row["said"] == row["texts"][name])

    words = sum(len(row["said"].split()) for row in rows)
    result: Row = {"commands": len(rows), "words": words}
    result["speakers"] = len({row["speaker"] for row in rows})
    for name in VARIANTS:
        wrong = sum(errors(row, name) for row in rows)
        result[name] = {
            "wrong_words": wrong,
            "wer": round(100 * wrong / words, 2),
            "wer_interval": drawn_over_speakers(
                rows, lambda r, n=name: errors(r, n), lambda r: len(r["said"].split())
            ),
            "right": sum(right(row, name) for row in rows),
            "empty": sum(not row["texts"][name] for row in rows),
            "won": sum(right(r, name) and not right(r, "product") for r in rows),
            "lost": sum(right(r, "product") and not right(r, name) for r in rows),
            "difference_in_right_percent": drawn_over_speakers(
                rows, lambda r, n=name: right(r, n) - right(r, "product"), lambda _: 1
            ),
        }
    kinds: Counter[str] = Counter()
    for row in rows:
        for said, written, count in mistakes(row["said"], row["texts"]["product"]):
            kinds[sort_by_rule(said, written)] += count
    result["sorted_by_rule"] = dict(kinds)
    print("RESULT", json.dumps(result))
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
