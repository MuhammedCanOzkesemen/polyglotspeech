"""The training of Nano with labels of the 2B model, in four stages.

Plan and rules, fixed before the first training: docs/nano-training-plan.md. WORK holds sound and
texts of public recordings and is thrown away. REPORT gets numbers only.

    python scripts/polish_training_data.py WORK/sentences.jsonl REPORT/sentences.json
    python scripts/training_independence.py WORK/sentences.jsonl REPORT/independence.json \
        WORK/videos.jsonl
    python scripts/nano_training.py sound WORK REPORT    reads the recordings, keeps the speech
    python scripts/nano_training.py labels WORK REPORT   the 2B model writes the texts
    python scripts/nano_training.py train WORK REPORT    a T4; --seed for a second run
    python scripts/nano_training.py choose WORK REPORT   checkpoint and strength

With --rehearsal everything is much smaller, for a CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from polyglotspeech.eval.finetuning import CHOICE, GUARDED, choose, score
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import DETECTION_SETTINGS, DetectionMode, SileroDetector
from polyglotspeech.pipeline.audio import AudioError, AudioLimits, read_recording
from polyglotspeech.pipeline.speech import at_level, find_speech
from polyglotspeech.text import normalize
from polyglotspeech.train.mixture import (
    ENGLISH,
    SENTENCES,
    VIDEOS,
    Clip,
    batches,
    passes,
    rate_at,
    usable_label,
)

Row = dict[str, Any]
RATE = 16_000
LEVEL = -20.0
SEED = 26
HELD_ENGLISH_TEXTS = 110  # about 190 recordings that watch over English
MOST_LOST_VIDEOS = 1 / 3
# At most what the trial has measured on a T4: 4 recordings of 28 s, or 16 short ones.
PADDED_SECONDS, MOST_IN_BATCH = 96.0, 16
RATE_OF_LEARNING, PASSES, CHECKPOINTS = 5e-5, 2, 4
STRENGTHS = (0.5, 1.0)
MOST_SKIPPED = 0.02  # of the steps; FP16 skips some at the beginning
FEW = 12  # recordings of each source in a rehearsal
SAMPLE = 120  # recordings of one source, to see how many labels are used
_worker: dict[str, Any] = {}


def write(path: Path, rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def report(folder: Path, name: str, result: Row) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT", name, json.dumps(result), flush=True)


# ---------------------------------------------------------------- sound


def listed(work: Path) -> list[Row]:
    """Every recording of the training and of the choice, with the place of its sound."""
    from polish_training_data import VOXPOPULI
    from polish_training_data import read as columns

    from polyglotspeech.data import FLEURS_REPO_ID, FLEURS_REVISION, MLS_REPO_ID, MLS_REVISION

    fleurs = (FLEURS_REPO_ID, FLEURS_REVISION)
    sources = {
        "parliament": VOXPOPULI,
        "books": (MLS_REPO_ID, MLS_REVISION),
        "sentences": fleurs,
    }
    found = []
    for row in read(work / "sentences.jsonl"):
        repository, revision = sources[row["source"]]
        found.append(
            {
                "set": row["set"],
                "group": SENTENCES if row["set"] == "train" else "parliament",
                "source": row["source"],
                "language": Language.POLISH.value,
                "known": normalize(row["text"], Language.POLISH),
                "file": f"datasets/{repository}@{revision}/{row['file']}",
                "row": row["row"],
            }
        )
    found += [
        {"set": row["set"], "group": VIDEOS, "source": VIDEOS, "language": Language.POLISH.value}
        | {"known": row["words"], "file": row["file"], "row": row["row"]}
        for row in read(work / "videos.jsonl")
    ]
    file = "parquet-data/en_us/train-00000-of-00001.parquet"
    texts = [
        normalize(row["raw_transcription"], Language.ENGLISH)
        for row in columns(fleurs, file, ["raw_transcription"])
    ]
    # Several people read the same sentence, so whole sentences are set aside.
    different = sorted(set(texts))
    order = np.random.default_rng(SEED).permutation(len(different))[:HELD_ENGLISH_TEXTS]
    held = {different[place] for place in order}
    found += [
        {"set": "select" if text in held else "train", "group": ENGLISH, "source": ENGLISH}
        | {"language": Language.ENGLISH.value, "known": text}
        | {"file": f"datasets/{fleurs[0]}@{fleurs[1]}/{file}", "row": number}
        for number, text in enumerate(texts)
    ]
    return [{"number": number} | row for number, row in enumerate(r for r in found if r["known"])]


def few(rows: Sequence[Row]) -> list[Row]:
    """A few recordings of every source, for a rehearsal."""
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row["file"], row["row"])):
        groups[row["set"], row["source"]].append(row)
    return [row for members in groups.values() for row in members[:FEW]]


def patiently(action: Callable[[], Any]) -> Any:
    """Free downloads are sometimes refused for a while."""
    for wait in (5, 30, 90, 180, 300):
        try:
            return action()
        except (OSError, RuntimeError) as error:
            print(f"Again in {wait} s: {type(error).__name__} {error}"[:200], flush=True)
            time.sleep(wait)
    return action()


def row_groups(file: str) -> list[int]:
    """Number of rows in each part of a Parquet file."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(file, "rb") as stream:
        metadata = pq.ParquetFile(stream).metadata
        return [metadata.row_group(number).num_rows for number in range(metadata.num_row_groups)]


def start_worker() -> None:
    import torch

    torch.set_num_threads(1)
    # Only the speech, as docs/polish-finetuning-feasibility.md found best for Nano.
    settings = replace(DETECTION_SETTINGS[DetectionMode.ANSWERS], short_seconds=60.0)
    _worker["detector"] = SileroDetector.load(settings)


def cut(task: tuple[str, int, list[tuple[int, int]]]) -> list[tuple[int, str, Any]]:
    """For one part of a file: number, what happened, and the speech in 16 bits."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    file, group, wanted = task

    def download() -> Any:
        with HfFileSystem().open(file, "rb") as stream:
            return pq.ParquetFile(stream).read_row_group(group, columns=["audio"])["audio"]

    column = patiently(download)
    found: list[tuple[int, str, Any]] = []
    for place, number in wanted:
        try:
            audio = read_recording(column[place].as_py()["bytes"], AudioLimits(max_seconds=60))
        except AudioError:
            found.append((number, "not readable", None))
            continue
        audio = at_level(audio, LEVEL)
        pieces = find_speech(_worker["detector"], audio)
        if len(pieces) != 1:  # a long pause divides it, but the text belongs to all of it
            found.append((number, "several pieces" if pieces else "no speech", None))
            continue
        speech = audio[pieces[0].start : pieces[0].end]
        found.append((number, "used", np.round(speech * 32767).astype(np.int16)))
    return found


def sample(rows: Sequence[Row], source: str) -> list[Row]:
    """Recordings of one source for the training, evenly from its whole list."""
    members = [row for row in rows if (row["set"], row["source"]) == ("train", source)]
    return [members[n * len(members) // SAMPLE] for n in range(SAMPLE)]


def sound(work: Path, folder: Path, rehearsal: bool, only: str | None) -> None:
    started = time.perf_counter()
    rows = listed(work)
    if only:
        rows = sample(rows, only)
    elif rehearsal:
        rows = few(rows)
    of_file: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        of_file[row["file"]].append(row)
    tasks = []
    for file, members in sorted(of_file.items()):
        start = 0
        for group, size in enumerate(patiently(lambda f=file: row_groups(f))):
            places = [(row["row"] - start, row["number"]) for row in members]
            wanted = [(place, number) for place, number in places if 0 <= place < size]
            if wanted:
                tasks.append((file, group, wanted))
            start += size
    planned = sum(len(wanted) for *_, wanted in tasks)
    if planned != len(rows):
        raise AssertionError(f"{len(rows)} recordings are listed, but {planned} have a place")
    print(len(rows), "recordings in", len(tasks), "parts of", len(of_file), "files", flush=True)

    outcome: dict[int, Row] = {}
    offset = 0
    context = multiprocessing.get_context("spawn")
    with (
        context.Pool(os.cpu_count(), initializer=start_worker) as pool,
        (work / "sound.pcm").open("wb") as output,
    ):
        for done, results in enumerate(pool.imap(cut, tasks), start=1):
            for number, what, speech in results:
                size = 0 if speech is None else speech.size
                outcome[number] = {"outcome": what, "offset": offset, "samples": size}
                if size:
                    output.write(speech.tobytes())
                    offset += size
            if done % 50 == 0:
                minutes = (time.perf_counter() - started) / 60
                print(f"{done} of {len(tasks)} parts, {minutes:.0f} minutes", flush=True)
    rows = [row | outcome[row["number"]] for row in rows]
    write(work / "index.jsonl", rows)
    result: Row = {"minutes": round((time.perf_counter() - started) / 60, 1)}
    result["gigabytes"] = round(2 * offset / 1e9, 2)
    for key in dict.fromkeys((row["set"], row["source"]) for row in rows):
        members = [row for row in rows if (row["set"], row["source"]) == key]
        what = dict.fromkeys(sorted({row["outcome"] for row in members}), 0)
        for row in members:
            what[row["outcome"]] += 1
        result[", ".join(key)] = {"listed": len(members), "hours": hours(members)} | what
    report(folder, "sound", result)


def hours(rows: Iterable[Row]) -> float:
    return round(sum(row["samples"] for row in rows) / RATE / 3600, 2)


class Speech:
    """The speech that the first stage has written."""

    def __init__(self, work: Path) -> None:
        self.rows = {row["number"]: row for row in read(work / "index.jsonl")}
        self._samples = np.memmap(work / "sound.pcm", dtype=np.int16, mode="r")

    def audio(self, clip: Clip) -> Any:
        row = self.rows[clip.number]
        part = self._samples[row["offset"] : row["offset"] + row["samples"]]
        return (part / 32767).astype(np.float32)

    def clips(self, part: str) -> list[Clip]:
        return [
            Clip(row["number"], row["group"], Language(row["language"]), row["samples"] / RATE)
            for row in self.rows.values()
            if row["set"] == part and row["outcome"] == "used"
        ]


# ---------------------------------------------------------------- labels


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def texts_of(model: Any, speech: Speech, clips: Sequence[Clip]) -> dict[int, str]:
    found = {}
    plan = batches(clips, np.random.default_rng(SEED), PADDED_SECONDS, MOST_IN_BATCH)
    for number, batch in enumerate(plan, start=1):
        written = model.transcribe([speech.audio(clip) for clip in batch], batch[0].language)
        found.update(zip((clip.number for clip in batch), written, strict=True))
        if number % 200 == 0:
            print(number, "of", len(plan), "batches", flush=True)
    return found


def labels(work: Path, folder: Path) -> None:
    from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber

    started = time.perf_counter()
    speech = Speech(work)
    # The other recordings of the choice have texts written by people.
    clips = speech.clips("train") + [c for c in speech.clips("select") if c.group == VIDEOS]
    teacher = CohereTranscriber.from_pretrained(COHERE_MODELS["cohere-transcribe-2"], device())
    written = texts_of(teacher, speech, clips)
    rows = []
    for clip in clips:
        row, text = speech.rows[clip.number], written[clip.number]
        words = normalize(text, clip.language)
        usable = usable_label(clip.group, row["known"], words)
        rows.append({"number": clip.number, "text": text, "words": words, "usable": usable})
    write(work / "labels.jsonl", rows)

    kept = {row["number"] for row in rows if row["usable"]}
    result: Row = {"minutes": round((time.perf_counter() - started) / 60, 1)}
    for key in dict.fromkeys((r["set"], r["source"]) for r in speech.rows.values()):
        members = [r for r in speech.rows.values() if (r["set"], r["source"]) == key]
        if key[0] == "train" or key[1] == VIDEOS:
            stays = [row for row in members if row["number"] in kept]
            result[", ".join(key)] = {"listed": len(members), "kept": len(stays)}
            result[", ".join(key)]["hours"] = hours(stays)
    report(folder, "labels", result)
    videos = result.get(f"train, {VIDEOS}")
    if videos and videos["kept"] < (1 - MOST_LOST_VIDEOS) * videos["listed"]:
        raise SystemExit("STOP: more than a third of the videos is left out")


# ---------------------------------------------------------------- training


def train(work: Path, folder: Path, seed: int, rehearsal: bool) -> None:
    import torch
    from finetuning_trial import Steps, peak

    from polyglotspeech.train.cohere import (
        LORA_TARGETS,
        add_adapter,
        load_original,
        require_ordinary_weights,
        training_inputs,
    )

    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng([SEED, seed])
    speech = Speech(work)
    text = {row["number"]: row["text"] for row in read(work / "labels.jsonl") if row["usable"]}
    clips = [clip for clip in speech.clips("train") if clip.number in text]
    rounds = passes(clips, PASSES, rng)
    plan = [
        batch
        for chosen in rounds
        for batch in batches(chosen, rng, PADDED_SECONDS, 4 if rehearsal else MOST_IN_BATCH)
    ]
    saved_at = {math.ceil(len(plan) * k / CHECKPOINTS): k for k in range(1, CHECKPOINTS + 1)}
    print(len(clips), "recordings,", len(plan), "steps", flush=True)

    where = device()
    model, processor = load_original(where)
    model = add_adapter(model, LORA_TARGETS["encoder and decoder"])
    require_ordinary_weights(model)
    training = Steps(model, RATE_OF_LEARNING)
    losses, preparing = [], 0.0
    for number, batch in enumerate(plan, start=1):
        begin = time.perf_counter()
        inputs = training_inputs(
            processor,
            [speech.audio(clip) for clip in batch],
            [text[clip.number] for clip in batch],
            batch[0].language,
        ).to(where)
        preparing += time.perf_counter() - begin
        training.optimizer.param_groups[0]["lr"] = rate_at(number, len(plan), RATE_OF_LEARNING)
        losses.append(training.step(inputs))
        if training.skipped > 10 + MOST_SKIPPED * number:
            raise SystemExit("STOP: too many steps without a usable gradient")
        if number % 100 == 0:
            minutes, loss = (time.perf_counter() - started) / 60, np.mean(losses[-100:])
            print(f"step {number}, loss {loss:.3f}, {minutes:.0f} min", flush=True)
        if number in saved_at:
            model.save_pretrained(str(work / "checkpoints" / str(saved_at[number])))
    quarters = [float(np.nanmean(part)) for part in np.array_split(losses, 2 * CHECKPOINTS)]
    result: Row = {
        "seed": seed,
        "recordings": len(clips),
        "steps": len(plan),
        "saved_after": sorted(saved_at),
        "skipped": training.skipped,
        "losses": [round(loss, 4) for loss in quarters],
        "hours_of_speech": [
            {
                group: round(sum(c.seconds for c in chosen if c.group == group) / 3600, 2)
                for group in (VIDEOS, SENTENCES, ENGLISH)
            }
            for chosen in rounds
        ],
        "seconds_preparing": round(preparing, 1),
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "peak_gb": peak(),
    }
    report(folder, "training", result)


# ---------------------------------------------------------------- choice


def rates(model: Any, speech: Speech, known: dict[int, str]) -> dict[str, float]:
    """Wrong words in percent, for each group of the recordings that were set aside."""
    clips = [clip for clip in speech.clips("select") if clip.number in known]
    written = texts_of(model, speech, clips)
    wrong: dict[str, int] = defaultdict(int)
    words: dict[str, int] = defaultdict(int)
    for clip in clips:
        said, heard = known[clip.number], normalize(written[clip.number], clip.language)
        wrong[clip.group] += word_errors(said, heard).errors
        words[clip.group] += len(said.split())
    return {group: 100 * wrong[group] / words[group] for group in sorted(words)}


def choice(work: Path, folder: Path, adapter: Path, rehearsal: bool) -> None:
    from polyglotspeech.asr.cohere import CohereTranscriber
    from polyglotspeech.train.cohere import NANO, load_trained, scaled_configuration

    started = time.perf_counter()
    speech, where = Speech(work), device()
    known = {
        clip.number: speech.rows[clip.number]["known"]
        for clip in speech.clips("select")
        if clip.group != VIDEOS
    }
    selected = {clip.number for clip in speech.clips("select")}
    known |= {
        row["number"]: row["words"]
        for row in read(work / "labels.jsonl")
        if row["usable"] and row["number"] in selected
    }
    start = rates(CohereTranscriber.from_pretrained(NANO, where), speech, known)
    if set(start) != {*CHOICE, *GUARDED}:
        raise AssertionError(f"The choice needs other recordings than {sorted(start)}")
    print("start", start, flush=True)
    candidates, places = {}, {}
    for number in range(1, CHECKPOINTS + 1):
        for strength in STRENGTHS:
            name = f"checkpoint {number}, strength {strength:g}"
            places[name] = (work / "checkpoints" / str(number), strength)
            candidates[name] = rates(load_trained(places[name][0], where, strength), speech, known)
            print(name, candidates[name], flush=True)
    chosen = choose(start, candidates)
    if rehearsal and chosen is None:
        chosen = list(places)[-2]  # half strength, so that the rest of the way is tried
    shutil.rmtree(adapter, ignore_errors=True)
    result: Row = {"recordings": len(known), "start": start, "candidates": candidates}
    result["scores"] = {name: score(start, found) for name, found in candidates.items()}
    result |= {"chosen": chosen, "adapter_sha256": None}
    if chosen:
        source, strength = places[chosen]
        # The strength becomes a part of the adapter, so that nobody can forget it.
        scaled_configuration(source, strength).save_pretrained(str(adapter))
        shutil.copy(source / "adapter_model.safetensors", adapter)
        if rates(load_trained(adapter, where), speech, known) != candidates[chosen]:
            raise AssertionError("The saved adapter is not the chosen one")
        content = (adapter / "adapter_model.safetensors").read_bytes()
        result["adapter_sha256"] = hashlib.sha256(content).hexdigest()
    result["minutes"] = round((time.perf_counter() - started) / 60, 1)
    report(folder, "choice", result)
    if chosen is None:
        print("STOP: no candidate is better than the start")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sound", "labels", "train", "choose"))
    parser.add_argument("work", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--adapter", type=Path, help="where the chosen adapter is written")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--only", metavar="SOURCE", help="only a sample of one source")
    given = parser.parse_args()
    if given.stage == "sound":
        sound(given.work, given.report, given.rehearsal, given.only)
    elif given.stage == "labels":
        labels(given.work, given.report)
    elif given.stage == "train":
        train(given.work, given.report, given.seed, given.rehearsal)
    else:
        choice(given.work, given.report, given.adapter or given.work / "adapter", given.rehearsal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
