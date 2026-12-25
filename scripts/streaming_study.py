"""How good and how fast is live text in Polish and English?

The same recordings for the streaming model at three delays and for the reference, Cohere, which
hears each recording as a whole. Validation data only, no training.

    python scripts/streaming_study.py run pl|en 320|560|1120|reference REPORT.jsonl
    python scripts/streaming_study.py compare FOLDER SUMMARY.json
    python scripts/streaming_study.py check pl|en
"""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.engines import TRANSFORMERS
from polyglotspeech.asr.streaming import STAGES, StreamingRecognizer, StreamingSession
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import (
    AMI_HEADSET,
    EDACC,
    Split,
    download_conversations,
    download_mls_dev,
    download_split,
    iter_conversation_samples,
    iter_mls_samples,
    iter_samples,
)
from polyglotspeech.data.commands import download_commands, iter_commands
from polyglotspeech.eval.metrics import char_errors, word_errors
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import resample
from polyglotspeech.text import normalize

RATE = 16_000
COUNT = 80  # recordings of each set
SHORT_WORDS = 3
REFERENCE = "reference"
Audio = npt.NDArray[np.float32]
Row = dict[str, Any]
Recording = tuple[str, str, str, Audio]  # set, speaker, text, sound


def evenly(items: list[Any], wanted: int = COUNT) -> list[Any]:
    count = min(len(items), wanted)
    return [items[number * len(items) // count] for number in range(count)]


def telephone(audio: Audio) -> Audio:
    """300 to 3400 Hz, 8 kHz and the 8-bit mu-law steps of a call or an old Bluetooth headset."""
    narrow = resample(audio, RATE, 8_000)
    spectrum = np.fft.rfft(narrow)
    pitch = np.fft.rfftfreq(narrow.size, 1 / 8_000)
    spectrum[(pitch < 300) | (pitch > 3400)] = 0
    narrow = np.clip(np.fft.irfft(spectrum, narrow.size), -1, 1)
    packed = np.sign(narrow) * np.log1p(255 * np.abs(narrow)) / np.log(256)
    packed = np.round(packed * 127) / 127
    narrow = np.sign(packed) * np.expm1(np.abs(packed) * np.log(256)) / 255
    return resample(narrow.astype(np.float32), 8_000, RATE)


def recordings(language: Language) -> Iterator[Recording]:
    path = download_split(language, Split.VALIDATION)
    for number, sample in enumerate(evenly(list(iter_samples(path, language)))):
        yield "read", "", sample.raw_transcription, sample.audio
        if number % 2 == 0:
            yield "read, telephone", "", sample.raw_transcription, telephone(sample.audio)
    if language is Language.POLISH:
        # The first file was used to test short answers. This one is new.
        commands = list(iter_commands(download_commands([1])[0]))
        short = [c for c in commands if len(c.raw_transcription.split()) <= SHORT_WORDS]
        long = [c for c in commands if len(c.raw_transcription.split()) > SHORT_WORDS]
        for name, found in (("short commands", short), ("commands", long)):
            for command in evenly(found):
                yield name, command.speaker_id, command.raw_transcription, command.audio
                if name == "commands":
                    sound = telephone(command.audio)
                    yield f"{name}, telephone", command.speaker_id, command.raw_transcription, sound
        for book in evenly(list(iter_mls_samples(download_mls_dev())), COUNT // 2):
            yield "books", book.speaker_id, book.raw_transcription, book.audio
        return
    for name, source in (("meetings", AMI_HEADSET), ("accents", EDACC)):
        for part in evenly(list(iter_conversation_samples(source, download_conversations(source)))):
            yield name, str(part.sample_id), part.raw_transcription, part.audio


def timing(session: StreamingSession, audio: Audio) -> Row:
    """What a person would have waited, if the sound had arrived while it was spoken."""
    seconds = audio.size / RATE
    onset = int(np.argmax(np.abs(audio) > 0.1 * np.abs(audio).max())) / RATE
    ready, first = 0.0, None
    for block in session.blocks:
        # Silence that only fills the last block does not have to be waited for.
        ready = max(ready, min(block.heard_seconds, seconds)) + sum(block.stage_seconds.values())
        if first is None and block.new_tokens:
            first = ready - onset
    stages = {stage: sum(b.stage_seconds[stage] for b in session.blocks) for stage in STAGES}
    return {
        "first_text": first,
        "after_the_end": ready - seconds,
        "stages": {name: round(value, 4) for name, value in stages.items()},
        "blocks": [round(sum(b.stage_seconds.values()), 4) for b in session.blocks],
    }


def run(code: str, system: str, output: Path) -> None:
    language = Language(code)
    streaming = system != REFERENCE
    if streaming:
        recognizer = StreamingRecognizer.from_pretrained(delay_ms=int(system))
    else:
        spec = COHERE_MODELS["cohere-transcribe-2"]
        model = _load_transcriber("cpu", None, spec, None, TRANSFORMERS)
    rows: list[Row] = []
    for number, (name, speaker, said, audio) in enumerate(recordings(language)):
        for _ in range(2 if number == 0 else 1):  # the first call is slower
            begin = time.perf_counter()
            if streaming:
                session = recognizer.start(language)
                session.feed(audio)
                text = session.finish()
            else:
                text = model.transcribe([audio], language)[0]
            spent = time.perf_counter() - begin
        reference, written = normalize(said, language), normalize(text, language)
        if not reference:
            continue
        words, letters = word_errors(reference, written), char_errors(reference, written)
        row: Row = {"language": code, "system": system, "set": name, "number": number}
        row |= {"speaker": speaker, "seconds": round(audio.size / RATE, 3)}
        row["spent"] = round(spent, 4)
        row |= {"word_errors": words.errors, "words": words.reference_length}
        row |= {"letter_errors": letters.errors, "letters": letters.reference_length}
        row |= {"right": reference == written, "empty": not written}
        if streaming:
            row |= timing(session, audio)
        rows.append(row | {"reference": reference, "text": written})
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    machine: Row = {"cores": os.cpu_count(), "processor": processor_name()}
    machine["memory_gb"] = round(memory, 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row | machine, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "recordings", machine)


def processor_name() -> str:
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    names = (line.split(":")[1].strip() for line in lines if line.startswith("model name"))
    return next(names, platform.processor())


def check(code: str) -> None:
    """The published model has to write the same with our search and with that of transformers."""
    import torch

    language, delay = Language(code), 560
    recognizer = StreamingRecognizer.from_pretrained(delay_ms=delay)
    model, processor = recognizer.model, recognizer.processor
    path = download_split(language, Split.VALIDATION)
    samples = evenly(list(iter_samples(path, language)), 6)
    for sample in samples:
        session = recognizer.start(language)
        session.feed(sample.audio)
        count, position = len(session.blocks), 0
        features = []
        for number in range(count):
            frames = 8 * (recognizer.lookahead + 1) if number else 1 + 8 * recognizer.lookahead
            start = position * 160 - 256 if number else 0
            end = start + frames * 160 + 400 if number else (frames - 1) * 160 + 200
            block = processor.feature_extractor(
                sample.audio[start:end],
                sampling_rate=RATE,
                center=number == 0,
                return_tensors="pt",
            )
            features.append(block.input_features[:, :frames])
            position += frames
        with torch.inference_mode():
            output = model.generate(
                input_features=(block for block in features),
                num_lookahead_tokens=recognizer.lookahead,
                prompt_ids=torch.tensor([processor.prompt_dictionary[code]]),
            )
        blank = model.config.blank_token_id
        expected = [token for token in output.sequences[0].tolist() if token != blank]
        print(len(expected), "tokens,", session.text)
        if expected != session.tokens or not expected:
            raise AssertionError(processor.tokenizer.decode(expected))


def interval(rows: list[Row], errors: str, size: str) -> tuple[float, float]:
    """95% interval of an error rate, drawn over speakers where they are known."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["speaker"] or f"recording {row['number']}"].append(row)
    sums = np.array(
        [[sum(r[errors] for r in group), sum(r[size] for r in group)] for group in groups.values()]
    )
    rng = np.random.default_rng(11)
    drawn = sums[rng.integers(len(sums), size=(4000, len(sums)))].sum(axis=1)
    low, high = np.quantile(100 * drawn[:, 0] / drawn[:, 1], [0.025, 0.975])
    return round(float(low), 1), round(float(high), 1)


def compare(folder: Path, output: Path) -> None:
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for path in sorted(folder.rglob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            groups[row["language"], row["system"], row["set"]].append(row)
            groups[row["language"], row["system"], "all"].append(row)
    # The streaming model writes numbers as words, Cohere and FLEURS write digits. A recording is
    # left out for every system if one of the texts has a digit.
    numbers = {
        (row["language"], row["number"])
        for rows in groups.values()
        for row in rows
        if re.search(r"\d", row["reference"] + row["text"])
    }
    results = []
    for (language, system, name), rows in groups.items():
        result: Row = {"language": language, "system": system, "set": name, "count": len(rows)}
        plain = [row for row in rows if (language, row["number"]) not in numbers]
        plain_words = sum(row["words"] for row in plain)
        result["count_without_numbers"] = len(plain)
        result["wer_without_numbers"] = round(
            100 * sum(row["word_errors"] for row in plain) / plain_words, 2
        )
        result["interval_without_numbers"] = interval(plain, "word_errors", "words")
        words = sum(row["words"] for row in rows)
        result["wer"] = round(100 * sum(row["word_errors"] for row in rows) / words, 2)
        result["wer_interval"] = interval(rows, "word_errors", "words")
        letters = sum(row["letters"] for row in rows)
        result["cer"] = round(100 * sum(row["letter_errors"] for row in rows) / letters, 2)
        result["right"] = sum(row["right"] for row in rows)
        result["empty"] = sum(row["empty"] for row in rows)
        sound = sum(row["seconds"] for row in rows)
        result["real_time_factor"] = round(sum(row["spent"] for row in rows) / sound, 3)
        result["memory_gb"] = rows[0]["memory_gb"]
        result["processor"] = rows[0]["processor"]
        if system != REFERENCE:
            first = [row["first_text"] for row in rows if row["first_text"] is not None]
            result["first_text"] = [round(float(q), 2) for q in np.quantile(first, [0.5, 0.95])]
            late = [row["after_the_end"] for row in rows]
            result["after_the_end"] = [round(float(q), 2) for q in np.quantile(late, [0.5, 0.95])]
            blocks = [seconds for row in rows for seconds in row["blocks"][1:]]
            quantiles = np.quantile(blocks, [0.5, 0.99])
            result["block"] = [round(float(q), 3) for q in (*quantiles, max(blocks))]
            spent = sum(sum(row["stages"].values()) for row in rows)
            result["stage_share"] = {
                stage: round(sum(row["stages"][stage] for row in rows) / spent, 3)
                for stage in STAGES
            }
        results.append(result)
        print("RESULT", *result.values(), sep=" | ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "run":
        run(rest[0], rest[1], Path(rest[2]))
    elif task == "check":
        check(rest[0])
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
