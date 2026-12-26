"""The table of success criteria for a trained Nano: once, on recordings that chose nothing.

Criteria: docs/polish-finetuning-feasibility.md, section 6. The start and the trained model hear the
same recordings through the pipeline of the product, one after the other on the same machine. ROWS
holds texts (some of them CC BY-NC-SA 4.0) and stays out of the repository; RESULT has numbers only.

    python scripts/nano_evaluation.py ADAPTER ROWS.jsonl RESULT.json [--rehearsal]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
from polyglotspeech.data import (
    Split,
    download_mls_dev,
    download_split,
    iter_mls_samples,
    iter_samples,
    load_acoustics,
)
from polyglotspeech.eval.errors import repeats_itself
from polyglotspeech.eval.finetuning import (
    BOOKS,
    COMMANDS,
    EARLIER,
    EARLIER_COMMANDS,
    ENGLISH,
    EXPECTED,
    READ,
    SOUNDS,
    START,
    TELEPHONE,
    TRAINED,
    errors,
    judge,
)
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    SpeechPipeline,
)
from polyglotspeech.pipeline.audio import AudioLimits, read_recording
from polyglotspeech.pipeline.speech import at_level
from polyglotspeech.text import normalize
from polyglotspeech.train.cohere import NANO, load_trained

Row = dict[str, Any]
RATE = 16_000
LEVEL = -20.0
POLISH = Language.POLISH
TEACHER = "2B"
# Some telephone recordings are longer than the minute that the product allows. None is left out.
LIMITS = AudioLimits(max_seconds=600)
SOUNDS_PER_CLASS, ROOMS = 25, 40
FEW = 3


def commands() -> Iterator[Row]:
    """All 2,024. The criterion is about 1,864: 160 were in the first studies of live text."""
    import finetuning_feasibility
    import short_commands_study as study
    from microphone_study import evenly

    short = study.SHORT_WORDS
    # The 600 commands that chose the preparation. The call opens the study for longer ones too.
    known = {row["name"] for row in finetuning_feasibility._commands()}
    everything = study.commands()
    earlier = set()
    for file in ("0-", "1-"):  # as in docs/short-commands-confirmation.md, section 2
        names = [
            row["name"]
            for row in everything
            if row["name"].startswith(file) and len(row["said"].split()) > short
        ]
        earlier.update(evenly(names, EARLIER_COMMANDS // 2))
    for row in everything:
        yield {
            "set": EARLIER if row["name"] in earlier else COMMANDS,
            "group": row["speaker"],
            "said": row["said"],
            "audio": row["audio"],
            "short": len(row["said"].split()) <= short,
            "read_before": row["name"] in known,
        }


def fleurs(language: Language) -> Iterator[Row]:
    for sample in iter_samples(download_split(language, Split.VALIDATION), language):
        yield {
            "group": f"{sample.row_index}",
            "said": sample.raw_transcription,
            "audio": sample.audio,
        }


def books() -> Iterator[Row]:
    for sample in iter_mls_samples(download_mls_dev()):
        yield {
            "group": sample.speaker_id,
            "said": sample.raw_transcription,
            "audio": sample.audio,
        }


def telephone() -> Iterator[Row]:
    from training_independence import TELEPHONE as SOURCE

    repository, revision = SOURCE
    path = hf_hub_download(
        repository, "pl-PL/train/0000.parquet", repo_type="dataset", revision=revision
    )
    table = pq.read_table(path, columns=["audio", "transcription"])
    for number, row in enumerate(table.to_pylist()):
        audio = read_recording(row["audio"]["bytes"], LIMITS)
        yield {"group": f"{number}", "said": row["transcription"], "audio": audio}


def sounds() -> Iterator[Row]:
    """The 190 of docs/short-commands-confirmation.md: 150 people without words, 40 empty rooms."""
    from microphone_study import SIMULATED, evenly, through
    from reference_comparison import PER_CLASS
    from silence_study import SECONDS, SOUND_SECONDS, VOCALSOUND, room

    library = load_acoustics()
    repository, revision = VOCALSOUND
    path = hf_hub_download(
        repository, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=revision
    )
    table = pq.read_table(path, columns=["audio", "answer"])
    places: dict[str, list[int]] = defaultdict(list)
    for number, name in enumerate(table.column("answer").to_pylist()):
        places[name].append(number)
    chosen = []
    for found in places.values():
        used = set(evenly(found, PER_CLASS))
        chosen += evenly([row for row in found if row not in used], SOUNDS_PER_CLASS)
    for number, row in enumerate(chosen):
        audio = read_recording(table.column("audio")[row]["bytes"].as_py(), LIMITS)
        loud = np.flatnonzero(np.abs(audio) > 0.1 * np.abs(audio).max())
        start = max(0, int(loud[0]) - RATE // 10) if loud.size else 0
        microphone = "headset" if number % 2 else "laptop"
        quieter = float(np.random.default_rng([48, number]).uniform(0, SIMULATED[microphone][1]))
        clip = audio[start : start + round(SOUND_SECONDS * RATE)]
        clip = through(microphone, clip, -quieter, 9500 + number, library)
        yield {"group": f"sound {row}", "said": "", "audio": clip}
    for number in range(ROOMS):
        level = -60.0 if number % 2 else -50.0
        clip = room(library, 9800 + number, level, round(SECONDS * RATE))
        yield {"group": f"room {number}", "said": "", "audio": clip}


def encoded(audio: Any) -> bytes:
    file = io.BytesIO()
    sf.write(file, audio, RATE, format="WAV", subtype="PCM_16")
    return file.getvalue()


def recordings() -> list[Row]:
    """All sets, complete. ``audio`` is prepared for Nano, ``plain`` for the 2B model."""
    sources = {
        COMMANDS: (commands(), POLISH),
        READ: (fleurs(POLISH), POLISH),
        BOOKS: (books(), POLISH),
        TELEPHONE: (telephone(), POLISH),
        ENGLISH: (fleurs(Language.ENGLISH), Language.ENGLISH),
        SOUNDS: (sounds(), POLISH),
    }
    found = []
    for name, (rows, language) in sources.items():
        members = []
        for row in rows:
            audio = row.pop("audio")
            members.append(
                {"set": name, "language": language, "short": False, "read_before": False}
                | row
                | {"said": normalize(row["said"], language)}
                | {"audio": encoded(at_level(audio, LEVEL))}
                | ({"plain": encoded(audio)} if name == COMMANDS else {})
            )
        if name != SOUNDS and not all(row["said"] for row in members):
            raise AssertionError(f"{name}: a recording has no text")
        groups = len({row["group"] for row in members})
        print(name, len(members), "of", groups, "groups", flush=True)
        found += members
    counts = Counter(row["set"] for row in found)
    if dict(counts) != EXPECTED | {EARLIER: EARLIER_COMMANDS}:
        raise AssertionError(f"The sets are not complete: {counts}")
    return found


def few(rows: list[Row]) -> list[Row]:
    """A few of every set, for a rehearsal: it shows that the way works, not how good Nano is."""
    kept: dict[Any, list[Row]] = defaultdict(list)
    for row in rows:
        members = kept[row["set"], row["short"], row["read_before"]]
        if len(members) < FEW:
            members.append(row)
    return [row for members in kept.values() for row in members]


def heard(pipeline: SpeechPipeline, recording: bytes, language: Language) -> Row:
    result = pipeline.transcribe(recording, language)
    text = normalize(result.text, language)
    return {
        "text": text,
        "loop": repeats_itself(text, result.text),
        "seconds": round(result.total_seconds, 4),
    }


def megabytes(model: CohereTranscriber) -> float:
    network = model._model
    tensors = [*network.parameters(), *network.buffers()]
    return round(sum(t.numel() * t.element_size() for t in tensors) / 1e6, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--rehearsal", action="store_true")
    given = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    everything = recordings()
    if given.rehearsal:
        everything = few(everything)
    usual = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    speech_only = SileroDetector.load(replace(usual, short_seconds=60.0))
    models = {
        START: CohereTranscriber.from_pretrained(NANO, device),
        TRAINED: load_trained(given.adapter, device),
    }
    sizes = {name: megabytes(model) for name, model in models.items()}
    pipelines = {name: SpeechPipeline(model, speech_only, LIMITS) for name, model in models.items()}
    for pipeline in pipelines.values():
        heard(pipeline, everything[0]["audio"], everything[0]["language"])  # the first is slower
    rows = []
    for number, recording in enumerate(everything):
        audio, plain = recording.pop("audio"), recording.pop("plain", None)
        row = recording | {"language": recording["language"].value}
        # The second call of a recording may be faster, so the order changes.
        for name in list(pipelines)[:: 1 if number % 2 else -1]:
            row[name] = heard(pipelines[name], audio, recording["language"])
        rows.append((row, plain))
        if number % 500 == 0:
            print(number, "of", len(everything), "recordings", flush=True)
    del models, pipelines
    if device == "cuda":
        torch.cuda.empty_cache()

    # Not a criterion: how far the 2B model is away, prepared as in the product.
    teacher = CohereTranscriber.from_pretrained(COHERE_MODELS["cohere-transcribe-2"], device)
    product = SpeechPipeline(teacher, SileroDetector.load(usual))
    for row, plain in rows:
        if plain is not None:
            row[TEACHER] = heard(product, plain, POLISH)
    found = [row for row, _ in rows]
    given.rows.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in found)
    given.rows.write_text("".join(lines), encoding="utf-8")

    spoken = [row for row in found if TEACHER in row and row["set"] == COMMANDS]
    words = sum(len(row["said"].split()) for row in spoken)
    adapter = (given.adapter / "adapter_model.safetensors").read_bytes()
    result = judge(found, sizes) | {
        "commands_wer_of_2B": round(100 * sum(errors(row, TEACHER) for row in spoken) / words, 2),
        "adapter_sha256": hashlib.sha256(adapter).hexdigest(),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    given.result.parent.mkdir(parents=True, exist_ok=True)
    given.result.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
