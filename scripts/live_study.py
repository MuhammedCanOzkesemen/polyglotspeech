"""Can Cohere itself write live text, and is it better than a streaming model on the same GPU?

Cohere hears the recording from the beginning again and again. Nemotron reads it once in blocks.
Both get the recordings of scripts/streaming_study.py. The final text always comes from Cohere and
is the one of today. Public validation data, no training. Plan and limits: docs/live-preview.md.

    python scripts/live_study.py run pl|en cohere|320|560|1120 REPORT.jsonl [--limit N] [--new]
    python scripts/live_study.py compare FOLDER SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from new_recordings import PARLIAMENT, new_recordings
from streaming_study import RATE, Audio, interval, processor_name, recordings, timing

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.engines import TRANSFORMERS
from polyglotspeech.asr.streaming import DELAYS, StreamingRecognizer
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.eval.live import (
    GRID_SECONDS,
    Reading,
    Shown,
    changed_words,
    first_time,
    replay,
    word_delays,
    wrong_words,
)
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.run import installed_commit
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.speech import DETECTION_SETTINGS, DetectionMode, SileroDetector
from polyglotspeech.text import normalize

COHERE = "cohere"
INTERVALS = (0.5, 1.0, 2.0)
MAIN_INTERVAL = 1.0  # the one that the limits in docs/live-preview.md are about
LITTLE_SILENCE = 0.3  # seconds before the first word, see docs/live-confirmation.md
Row = dict[str, Any]


def cohere_reader(language: Language) -> Callable[[Audio], Row]:
    """The text and the time of every beginning of a recording, and of the whole."""
    spec = COHERE_MODELS["cohere-transcribe-2"]
    model = _load_transcriber(None, None, spec, None, TRANSFORMERS)
    # The rule of the product: is somebody speaking at all?
    detector = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.GATE])

    def attempt(audio: Audio) -> Row:
        begin = time.perf_counter()
        speech = bool(detector.detect(audio))
        middle = time.perf_counter()
        text = model.transcribe([audio], language)[0]
        return {
            "text": normalize(text, language),
            "seconds": round(time.perf_counter() - middle, 4),
            "speech": speech,
            "detector": round(middle - begin, 4),
        }

    def read(audio: Audio) -> Row:
        size = round(GRID_SECONDS * RATE)
        ends = range(size, audio.size, size)
        return {"beginnings": [attempt(audio[:end]) for end in ends], "final": attempt(audio)}

    return read


def nemotron_reader(language: Language, delay: int, device: str) -> Callable[[Audio], Row]:
    recognizer = StreamingRecognizer.from_pretrained(delay_ms=delay, device=device)

    def read(audio: Audio) -> Row:
        session = recognizer.start(language)
        session.feed(audio)
        text = session.finish()
        states, count = [], 0
        for block in session.blocks:
            count += block.new_tokens
            shown = recognizer.processor.tokenizer.decode(
                session.tokens[:count], skip_special_tokens=True
            )
            states.append({"text": normalize(shown, language), "heard": block.heard_seconds})
        return {"states": states, "own_text": normalize(text, language), **timing(session, audio)}

    return read


def run(code: str, system: str, output: Path, limit: int | None, new: bool = False) -> None:
    import torch

    language, device = Language(code), "cuda" if torch.cuda.is_available() else "cpu"
    begin = time.perf_counter()
    if system == COHERE:
        read = cohere_reader(language)
    else:
        read = nemotron_reader(language, int(system), device)
    loading = time.perf_counter() - begin
    rows: list[Row] = []
    source = new_recordings() if new else recordings(language)
    for number, (name, speaker, said, audio) in enumerate(islice(source, limit)):
        if number == 0:
            read(audio)  # the first call is slower
        reference = normalize(said, language)
        if not reference:
            continue
        onset = int(np.argmax(np.abs(audio) > 0.1 * np.abs(audio).max())) / RATE
        row: Row = {"language": code, "system": system, "set": name, "number": number}
        row |= {"speaker": speaker, "duration": audio.size / RATE, "onset": onset}
        rows.append(row | {"reference": reference} | read(audio))
        if number % 50 == 0:
            print(number, name, f"{time.perf_counter() - begin:.0f} s", flush=True)
    gpu = device == "cuda"
    machine: Row = {
        "device": torch.cuda.get_device_name() if gpu else processor_name(),
        "precision": "fp16" if gpu else "fp32",
        "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if gpu else None,
        "gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2) if gpu else None,
        "memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "loading_seconds": round(loading, 1),
        "torch": torch.__version__,
        "commit": installed_commit(),
        "limit": limit,
        "new": new,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_suffix(".part")
    lines = (json.dumps(row | {"machine": machine}, ensure_ascii=False) + "\n" for row in rows)
    part.write_text("".join(lines), encoding="utf-8")
    part.replace(output)  # a file that exists is complete
    print(len(rows), "recordings", machine)


def reading(found: Row) -> Reading:
    words = tuple(found["text"].split())
    return Reading(words, found["seconds"], found["speech"], found["detector"])


def seen(row: Row, wait: float, gate: bool) -> tuple[list[Shown], float, float, int]:
    """The preview, how long it still works after the end, its computing time and attempts."""
    if row["system"] == COHERE:
        beginnings = {n: reading(b) for n, b in enumerate(row["beginnings"], start=1)}
        final = reading(row["final"])
        result = replay(beginnings, final, row["duration"], wait, gate=gate)
        busy = result.final_at - final.seconds - row["duration"]
        return list(result.shown), busy, result.computing_seconds, result.attempts
    shown: list[Shown] = []
    clock = computing = 0.0
    for state, spent in zip(row["states"], row["blocks"], strict=True):
        if state["heard"] > row["duration"]:
            break  # filled up with silence: at the end the final text comes from Cohere
        clock = max(clock, state["heard"]) + spent
        computing += spent
        words = tuple(state["text"].split())
        # A block can end inside a word, so the last one is not fixed yet.
        shown.append(Shown(clock, words, max(0, len(words) - 1)))
    return shown, clock - row["duration"], computing, len(shown)


def measure(row: Row, final: Row, wait: float = 0.0, gate: bool = True) -> Row:
    """What one recording was like. ``final`` is the same recording, as read by Cohere."""
    shown, busy, computing, attempts = seen(row, wait, gate)
    reference, last_text = row["reference"].split(), final["text"].split()
    onset, end = row["onset"], row["duration"]
    # Only what is on the screen while somebody speaks. Later the final text replaces it.
    during = [state for state in shown if state.at <= end] or shown[:1]
    first, first_fixed = first_time(shown), first_time(shown, fixed=True)
    right = [
        state.at for state in shown if state.words and last_text and state.words[0] == last_text[0]
    ]
    fixed = shown[-1].words[: shown[-1].fixed] if shown else ()
    own = row.get("own_text")  # the streaming model alone, as in scripts/streaming_study.py
    return {
        "speaker": row["speaker"],
        "number": row["number"],
        "duration": end,
        "words": len(reference),
        "final_words": len(last_text),
        "final_errors": word_errors(row["reference"], final["text"]).errors,
        "own_errors": None if own is None else word_errors(row["reference"], own).errors,
        "shown_words": sum(len(state.words) for state in during),
        "wrong_shown": sum(wrong_words(state.words, reference) for state in during),
        "changes": changed_words(shown, last_text),
        "own_changes": changed_words(shown, shown[-1].words) if shown else 0,
        "fixed_words": len(fixed),
        "fixed_changed": wrong_words(fixed, last_text),
        "first": None if first is None else first - onset,
        "first_fixed": None if first_fixed is None else first_fixed - onset,
        "first_right": right[0] - onset if right else None,
        "delays": word_delays(shown, onset, end),
        "waits_for_preview": max(0.0, busy),
        "final_after": max(0.0, busy) + final["seconds"],
        "computing": computing,
        "final_computing": final["seconds"],
        "attempts": attempts,
    }


def quantiles(values: Sequence[float]) -> list[float] | None:
    return [round(float(q), 2) for q in np.quantile(values, [0.5, 0.95])] if values else None


def summary(rows: list[Row]) -> Row:
    def total(key: str) -> float:
        return float(sum(row[key] or 0 for row in rows))

    def known(key: str) -> list[float]:
        return [row[key] for row in rows if row[key] is not None]

    def percent(part: str, whole: str) -> float | None:
        return round(100 * total(part) / total(whole), 2) if total(whole) else None

    speech = total("duration")
    wrong = ("wrong_shown", "shown_words")
    return {
        "recordings": len(rows),
        "wrong_in_preview": percent(*wrong),
        "wrong_interval": interval(rows, *wrong) if total(wrong[1]) else None,
        "final_wer": percent("final_errors", "words"),
        "own_wer": percent("own_errors", "words") if known("own_errors") else None,
        "first_text": quantiles(known("first")),
        "first_fixed_text": quantiles(known("first_fixed")),
        "first_right_word": quantiles(known("first_right")),
        "without_preview": sum(row["first"] is None for row in rows),
        "word_delay": quantiles([delay for row in rows for delay in row["delays"]]),
        "changes_per_word": round(total("changes") / max(1, total("final_words")), 3),
        "own_changes_per_word": round(total("own_changes") / max(1, total("final_words")), 3),
        "fixed_but_changed": percent("fixed_changed", "fixed_words"),
        "real_time_factor_preview": round(total("computing") / speech, 3),
        "real_time_factor_final": round(total("final_computing") / speech, 3),
        "computing_seconds_per_minute": round(
            60 * (total("computing") + total("final_computing")) / speech, 1
        ),
        "attempts_per_recording": round(total("attempts") / len(rows), 1),
        "waits_for_preview": quantiles(known("waits_for_preview")),
        "final_after": quantiles(known("final_after")),
    }


def compare(folder: Path, output: Path) -> None:
    rows: dict[tuple[str, str], dict[int, Row]] = defaultdict(dict)
    for path in sorted(folder.rglob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            rows[row["language"], row["system"]][row["number"]] = row
    results = []
    for (language, system), found in rows.items():
        finals = rows[language, COHERE]
        if found.keys() != finals.keys():
            raise ValueError(f"{language}, {system}: not the recordings of Cohere")
        variants = [(0.0, True)]
        if system == COHERE:
            variants = [(wait, gate) for wait in INTERVALS for gate in (True, False)]
        for wait, gate in variants:
            measured = {n: measure(r, finals[n]["final"], wait, gate) for n, r in found.items()}
            groups: dict[str, list[Row]] = defaultdict(list)
            for number, row in found.items():
                length = "up to 5 s" if row["duration"] <= 5 else "5 to 10 s"
                length = "over 10 s" if row["duration"] > 10 else length
                members = [row["set"]]
                if row["set"] != PARLIAMENT:  # reported alone
                    members += ["all", length]
                    if row["onset"] < LITTLE_SILENCE:
                        members.append("little silence")
                for group in members:
                    groups[group].append(measured[number])
            for group, part in groups.items():
                result: Row = {"language": language, "system": system, "set": group}
                if system == COHERE:
                    result |= {"interval": wait, "gate": gate}
                results.append(result | summary(part))
                if group == "all":
                    print("RESULT", json.dumps(results[-1]))
    machines = {
        f"{language}, {system}": next(iter(found.values()))["machine"]
        for (language, system), found in rows.items()
    }
    content = {"machines": machines, "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    one = tasks.add_parser("run")
    one.add_argument("language", choices=["pl", "en"])
    one.add_argument("system", choices=[COHERE, *map(str, DELAYS)])
    one.add_argument("output", type=Path)
    one.add_argument("--limit", type=int)
    one.add_argument("--new", action="store_true", help="recordings of the confirmation, Polish")
    both = tasks.add_parser("compare")
    both.add_argument("folder", type=Path)
    both.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.task == "run":
        if args.new and args.language != "pl":
            parser.error("the confirmation is Polish")
        run(args.language, args.system, args.output, args.limit, args.new)
    else:
        compare(args.folder, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
