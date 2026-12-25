"""Polish recordings that no study of live text has used, to confirm one result once.

Six sets have the sizes and conditions of scripts/streaming_study.py. They come from the same
validation data, without the recordings and the FLEURS sentences of the first study: the training
parts of FLEURS and MLS would be new to us, but Nemotron was trained on them. "parliament" adds
other speakers and longer speech. It is reported and decides nothing. No test file is opened.

    python scripts/new_recordings.py        # prints what is in it
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from streaming_study import COUNT, RATE, SHORT_WORDS, Recording, evenly, telephone

from polyglotspeech.data import (
    Split,
    download_mls_dev,
    download_split,
    iter_mls_samples,
    iter_samples,
)
from polyglotspeech.data.commands import Command, download_commands, iter_commands
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import AudioLimits, read_recording

PARLIAMENT = "parliament"
VOXPOPULI = ("facebook/voxpopuli", "42f01879c780b4a2e90ec0b4f616c2ece526e4f1")  # CC0
PER_SPEAKER = 2
SEED = 20_261_226


def is_short(command: Command) -> bool:
    return len(command.raw_transcription.split()) <= SHORT_WORDS


def commands() -> list[Recording]:
    """The first study took long commands from the second file only, and 80 of its short ones."""
    first, second = download_commands()
    short = [command for command in iter_commands(second) if is_short(command)]
    used = {command.row_index for command in evenly(short)}
    left = evenly([command for command in short if command.row_index not in used])
    found = [("short commands", c.speaker_id, c.raw_transcription, c.audio) for c in left]
    for command in evenly([command for command in iter_commands(first) if not is_short(command)]):
        speaker, said = command.speaker_id, command.raw_transcription
        found.append(("commands", speaker, said, command.audio))
        found.append(("commands, telephone", speaker, said, telephone(command.audio)))
    return found


def sentences() -> list[Recording]:
    """FLEURS, only sentences that the first study did not contain in any voice."""
    path = download_split(Language.POLISH, Split.VALIDATION)
    samples = list(iter_samples(path, Language.POLISH))
    used = {sample.raw_transcription for sample in evenly(samples)}
    left = evenly([sample for sample in samples if sample.raw_transcription not in used])
    found: list[Recording] = []
    for number, sample in enumerate(left):
        found.append(("read", "", sample.raw_transcription, sample.audio))
        if number % 2 == 0:
            found.append(("read, telephone", "", sample.raw_transcription, telephone(sample.audio)))
    return found


def books() -> list[Recording]:
    """Other segments of the same four readers: the validation part has no more readers."""
    samples = list(iter_mls_samples(download_mls_dev()))
    used = {sample.raw_transcription for sample in evenly(samples, COUNT // 2)}
    left = evenly([s for s in samples if s.raw_transcription not in used], COUNT // 2)
    return [("books", s.speaker_id, s.raw_transcription, s.audio) for s in left]


def parliament() -> list[Recording]:
    """VoxPopuli validation: at most two speeches of a person, drawn with a fixed seed."""
    repository, revision = VOXPOPULI
    path = hf_hub_download(
        repository,
        "pl/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    file = pq.ParquetFile(path)
    rows = file.read(columns=["normalized_text", "speaker_id"]).to_pylist()
    wanted = set(choose([(row["speaker_id"], row["normalized_text"]) for row in rows]))
    found: list[Recording] = []
    number = 0
    for batch in file.iter_batches(16, columns=["audio"]):
        for sound in batch.column("audio"):
            if number in wanted:
                audio = read_recording(sound["bytes"].as_py(), AudioLimits(max_seconds=60))
                speaker, said = rows[number]["speaker_id"], rows[number]["normalized_text"]
                found.append((PARLIAMENT, str(speaker), said, audio))
            number += 1
    return found


def choose(rows: list[tuple[str | None, str | None]]) -> list[int]:
    """The first speech of everybody in random order, then the second ones, up to COUNT."""
    speeches: dict[str, list[int]] = defaultdict(list)
    for number in np.random.default_rng(SEED).permutation(len(rows)).tolist():
        speaker, said = rows[number]
        if speaker and speaker != "None" and said and said.strip():
            speeches[speaker].append(number)
    turns = [[n[turn] for n in speeches.values() if turn < len(n)] for turn in range(PER_SPEAKER)]
    return [number for turn in turns for number in turn][:COUNT]


def new_recordings() -> list[Recording]:
    """Everything at once, so that a missing file is noticed before the measurement."""
    return [*commands(), *sentences(), *books(), *parliament()]


def main() -> int:
    sets: dict[str, list[Recording]] = defaultdict(list)
    for recording in new_recordings():
        sets[recording[0]].append(recording)
    for name, found in sets.items():
        speakers = len({speaker for _, speaker, _, _ in found if speaker}) or "unknown"
        seconds = np.quantile([audio.size / RATE for *_, audio in found], [0.5, 1.0])
        print(f"{name}: {len(found)} recordings, speakers {speakers}, {seconds.round(1)} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
