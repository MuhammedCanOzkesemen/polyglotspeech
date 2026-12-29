"""Why does a Polish word disappear when it is spoken at a normal loudness, but not when loud?

Plan and rules: docs/short-words.md, fixed before each run. The recordings are single words that
people spoke on their own (Lingua Libre, CC BY-SA 4.0 or CC0), played into recorded rooms.

    python scripts/short_words_study.py fetch MANIFEST FOLDER HALF PART PARTS
    python scripts/short_words_study.py cause MANIFEST FOLDER PART PARTS ROWS.jsonl
    python scripts/short_words_study.py second MANIFEST FOLDER PART PARTS ROWS.jsonl
    python scripts/short_words_study.py report FOLDER SUMMARY.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

RATE = 16_000
SOURCE = "https://commons.wikimedia.org/w/api.php?action=query&format=json&formatversion=2"
AGENT = "speech-research-script/1.0"
BEFORE_SECONDS, AFTER_SECONDS = 1.0, 0.8  # around the word: the trial had 2 to 3 s for one
# Name: loudness of the speech and of the room, in dBFS.
CONDITIONS = {
    # The same distance of 30 dB, only the volume changes.
    "volume -20": (-20.0, -50.0),
    "volume -30": (-30.0, -60.0),
    "volume -42": (-42.0, -72.0),
    "volume -55": (-55.0, -85.0),
    # The same room, the person speaks louder or more quietly.
    "voice -20": (-20.0, -60.0),
    "voice -40": (-40.0, -60.0),
    "voice -48": (-48.0, -60.0),
    "voice -54": (-54.0, -60.0),
}
DECIDING = ("volume -30", "volume -42", "voice -40")
UNSURE = 0.9  # the page marks texts below it
DIGITS = {"0": "zero", "1": "jeden", "5": "pięć", "10": "dziesięć"}  # no mistakes in the trial
Row = dict[str, Any]
Audio = Any


def manifest(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def ask(address: str) -> bytes:
    """With the pauses that the server asks for."""
    request = urllib.request.Request(address, headers={"User-Agent": AGENT})  # noqa: S310
    for _ in range(12):
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:  # noqa: S310
                return bytes(answer.read())
        except urllib.error.HTTPError as error:
            if error.code not in {429, 503}:
                raise
            time.sleep(float(error.headers.get("Retry-After") or 20) + 1)
    raise TimeoutError(address)


def fetch(entries: list[Row], folder: Path) -> None:
    """The list has page numbers, because the addresses contain the names of the speakers."""
    folder.mkdir(parents=True, exist_ok=True)
    addresses = {}
    for start in range(0, len(entries), 50):
        pages = "|".join(entry["page"] for entry in entries[start : start + 50])
        found = json.loads(ask(f"{SOURCE}&prop=imageinfo&iiprop=url&pageids={pages}"))
        for page in found["query"]["pages"]:
            addresses[str(page["pageid"])] = page["imageinfo"][0]["url"]
    for entry in entries:
        path = folder / f"{entry['sha1']}.wav"
        if path.exists():
            continue
        data = ask(addresses[entry["page"]])
        if hashlib.sha1(data).hexdigest() != entry["sha1"]:  # noqa: S324
            raise ValueError(f"{entry['sha1']}: another file")
        path.write_bytes(data)
        time.sleep(0.2)
    print(len(entries), "recordings")


def spoken_part(audio: Audio) -> Audio:
    """Without the quiet edges of the file, so that a loudness means the word."""
    loud = np.flatnonzero(np.abs(audio) > 0.03 * np.abs(audio).max())
    margin = RATE // 50
    return audio[max(0, int(loud[0]) - margin) : int(loud[-1]) + margin]


def in_room(word: Audio, speech: float, quiet: float, number: int, library: Any) -> Audio:
    """The word at one loudness in a recorded room at another, in 16 bits as the page sends it."""
    from silence_study import recorded, room, scaled

    before, after = round(BEFORE_SECONDS * RATE), round(AFTER_SECONDS * RATE)
    audio = room(library, 12_000 + number, quiet, before + word.size + after)
    audio[before : before + word.size] += scaled(word, speech)
    return recorded(audio)


def cleaner(audio: Audio, pieces: list[Any]) -> Audio:
    """Less of the room: its spectrum outside the speech is taken away from the whole recording."""
    size, step = 512, 128
    window = np.hanning(size + 1)[:-1]
    padded = np.pad(audio, (size, size))
    count = 1 + (padded.size - size) // step
    frames = np.stack([padded[i * step : i * step + size] * window for i in range(count)])
    spectrum = np.fft.rfft(frames)
    power = np.abs(spectrum) ** 2
    centre = np.arange(count) * step - size // 2
    outside = np.ones(count, dtype=bool)
    for piece in pieces:
        outside &= (centre < piece.start) | (centre > piece.end)
    if outside.sum() < 10:
        return audio
    noise = power[outside].mean(axis=0)
    gain = np.maximum(1 - 1.5 * noise / np.maximum(power, 1e-20), 0.05) ** 0.5
    smooth = (np.roll(gain, 1, axis=0) + gain + np.roll(gain, -1, axis=0)) / 3
    result, weight = np.zeros(padded.size), np.zeros(padded.size)
    for i, frame in enumerate(np.fft.irfft(spectrum * smooth, size)):
        result[i * step : i * step + size] += frame * window
        weight[i * step : i * step + size] += window**2
    clean = result / np.maximum(weight, 1e-3)
    return clean[size : size + audio.size].astype(np.float32)


class FirstToken:
    """Keeps the probability that the model writes nothing, and can forbid it."""

    def __init__(self, end: list[int], forbid: bool) -> None:
        self.end, self.forbid = end, forbid
        self.nothing: float | None = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.nothing is None:
            self.nothing = float(scores[0].float().softmax(dim=-1)[self.end].sum())
            if self.forbid:
                scores[:, self.end] = -float("inf")
        return scores


def writer(transcriber: Any) -> Callable[..., Row]:
    """The model of the product for one clip, with a look at the first token."""
    import torch

    from polyglotspeech.asr.cohere import TRANSCRIPT_MODE

    model, processor = transcriber._model, transcriber._processor
    end = model.generation_config.eos_token_id
    end = [end] if isinstance(end, int) else list(end)

    def write(clip: Audio, forbid: bool = False, beams: int = 1) -> Row:
        inputs = processor.apply_transcription_request(
            [clip], language="pl", transcript_mode=TRANSCRIPT_MODE
        ).to("cpu", dtype=model.dtype)
        first = FirstToken(end, forbid)
        with torch.inference_mode():
            tokens = model.generate(
                **inputs,
                do_sample=False,
                num_beams=beams,
                max_new_tokens=transcriber.decoding.max_new_tokens,
                logits_processor=[first],
            )
        text = processor.decode(
            tokens, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )[0]
        return {"text": str(text).strip(), "nothing": round(first.nothing or 0.0, 4)}

    return write


def plain(text: str) -> str:
    from polyglotspeech.languages import Language
    from polyglotspeech.text import normalize

    return " ".join(DIGITS.get(word, word) for word in normalize(text, Language.POLISH).split())


def cause(entries: list[Row], folder: Path, output: Path) -> None:
    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.data import load_acoustics
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SoundCheck,
    )
    from polyglotspeech.pipeline.audio import read_recording
    from polyglotspeech.pipeline.speech import find_speech, is_short

    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    detector, library, check = SileroDetector.load(settings), load_acoustics(), SoundCheck.load()
    model = COHERE_MODELS["cohere-transcribe-2"]
    write = writer(_load_transcriber("cpu", None, model, None, TRANSFORMERS))
    rows = []
    for entry in entries:
        original = read_recording((folder / f"{entry['sha1']}.wav").read_bytes())
        word = spoken_part(original)
        row: Row = {key: entry[key] for key in ("group", "speaker", "word")}
        row |= {"seconds": round(word.size / RATE, 2), "conditions": {}}
        row["studio"] = {"text": plain(write(original)["text"])}
        for name, (speech, quiet) in CONDITIONS.items():
            audio = in_room(word, speech, quiet, int(entry["number"]), library)
            pieces = find_speech(detector, audio)
            found: Row = {"pieces": len(pieces)}
            row["conditions"][name] = found
            if not pieces:
                continue
            start, end = round(BEFORE_SECONDS * RATE), round(BEFORE_SECONDS * RATE) + word.size
            first, last = pieces[0].start, pieces[-1].end
            found |= {
                "short": is_short(pieces, settings),
                "probability": round(max(piece.probability for piece in pieces), 3),
                "cut_start": round(max(0, first - start) / RATE, 3),
                "cut_end": round(max(0, end - last) / RATE, 3),
                "sound": round(check.score(audio, pieces), 2),
            }

            def around(before: float, after: float, sound: Audio = audio) -> Audio:
                low = first + round((0.3 - before) * RATE)  # noqa: B023
                high = last + round((after - 0.3) * RATE)  # noqa: B023
                return sound[max(0, low) : max(low + RATE // 10, high)]

            clips = [audio[piece.start : piece.end] for piece in pieces]
            texts = [write(clip) for clip in clips]
            product = {"text": plain(" ".join(text["text"] for text in texts))}
            product["nothing"] = max(text["nothing"] for text in texts)
            forced = product
            if not product["text"]:
                forced = {"text": plain(write(clips[0], forbid=True)["text"])}
            found["texts"] = {
                "product": product,
                "never nothing": forced,
                "little around": write(around(0.1, 0.1)),
                "more around": write(around(0.6, 0.6)),
                "more after": write(around(0.3, 0.8)),
                "silence around": write(np.pad(around(0.3, 0.3), RATE // 2)),
                "exact word": write(audio[max(0, start - 4800) : end + 4800]),
                "less room": write(around(0.3, 0.3, cleaner(audio, pieces))),
                "beams": write(around(0.3, 0.3), beams=5),
            }
            for text in found["texts"].values():
                text["text"] = plain(text["text"])
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "words")


def second_look(entries: list[Row], folder: Path, output: Path) -> None:
    """What the model writes when no word is left, and how sure it is with silence around."""
    import torch

    from polyglotspeech.asr.cohere import COHERE_MODELS, TRANSCRIPT_MODE
    from polyglotspeech.asr.confidence import ConfidenceRecorder
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.data import load_acoustics
    from polyglotspeech.pipeline import DETECTION_SETTINGS, DetectionMode, SileroDetector
    from polyglotspeech.pipeline.audio import read_recording
    from polyglotspeech.pipeline.speech import find_speech, is_short

    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    detector, library = SileroDetector.load(settings), load_acoustics()
    transcriber = _load_transcriber(
        "cpu", None, COHERE_MODELS["cohere-transcribe-2"], None, TRANSFORMERS
    )
    model, processor = transcriber._model, transcriber._processor

    def write(clip: Audio) -> Row:
        inputs = processor.apply_transcription_request(
            [clip], language="pl", transcript_mode=TRANSCRIPT_MODE
        ).to("cpu", dtype=model.dtype)
        recorder = ConfidenceRecorder(model.generation_config.eos_token_id)
        with torch.inference_mode():
            tokens = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=transcriber.decoding.max_new_tokens,
                logits_processor=[recorder],
            )
        raw = processor.tokenizer.decode(tokens[0], skip_special_tokens=False)
        text = processor.tokenizer.decode(tokens[0], skip_special_tokens=True)
        return {"raw": raw, "text": plain(text), "sure": round(recorder.confidences()[0], 4)}

    rows = []
    for entry in entries:
        word = spoken_part(read_recording((folder / f"{entry['sha1']}.wav").read_bytes()))
        row: Row = {key: entry[key] for key in ("group", "speaker", "word")} | {"conditions": {}}
        for name, (speech, quiet) in CONDITIONS.items():
            audio = in_room(word, speech, quiet, int(entry["number"]), library)
            pieces = find_speech(detector, audio)
            if len(pieces) != 1 or not is_short(pieces, settings):
                continue
            clip = audio[pieces[0].start : pieces[0].end]
            row["conditions"][name] = {
                "product": write(clip),
                "silence around": write(np.pad(clip, RATE // 2)),
            }
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "words")


def surer(found: Row) -> str:
    """Section 7: an unsure text is read again, and the surer one stays."""
    first, second = found["product"], found["silence around"]
    chosen = second if first["sure"] < UNSURE and second["sure"] > first["sure"] else first
    return str(chosen["text"])


def second_look_counts(rows: list[Row], conditions: tuple[str, ...] = DECIDING) -> Row:
    change: dict[str, int] = defaultdict(int)
    won = lost = 0
    for row in rows:
        for name in conditions:
            if found := row["conditions"].get(name):
                before = found["product"]["text"] == plain(row["word"])
                after = surer(found) == plain(row["word"])
                won += after and not before
                lost += before and not after
                change[row["speaker"]] += after - before
    return {
        "won": won,
        "lost": lost,
        "points": round(100 * (won - lost) / (len(rows) * len(conditions)), 1),
        "net_without_the_best_speaker": won - lost - max(change.values(), default=0),
    }


def report(folder: Path, output: Path) -> None:
    everything = [
        json.loads(line)
        for path in sorted(folder.rglob("*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]
    rows = [row for row in everything if "studio" in row]
    result: Row = {}
    if again := [row for row in everything if "studio" not in row]:
        result["second look"] = second_look_counts(again)
        print("SECOND LOOK", result["second look"])
    for group in sorted({row["group"] for row in rows}):
        ours = [row for row in rows if row["group"] == group]
        summary: Row = {
            "recordings": len(ours),
            "speakers": len({row["speaker"] for row in ours}),
            "studio_right": sum(row["studio"]["text"] == plain(row["word"]) for row in ours),
            "studio_empty": sum(not row["studio"]["text"] for row in ours),
        }
        for name in CONDITIONS:
            table: dict[str, Any] = {"not_heard": 0, "cut_start": 0, "cut_end": 0, "long": 0}
            texts: dict[str, dict[str, int]] = defaultdict(lambda: {"right": 0, "empty": 0})
            for row in ours:
                found = row["conditions"][name]
                if not found["pieces"]:
                    table["not_heard"] += 1
                    continue
                table["cut_start"] += found["cut_start"] > 0.03
                table["cut_end"] += found["cut_end"] > 0.03
                table["long"] += not found["short"]
                for system, text in found["texts"].items():
                    texts[system]["right"] += text["text"] == plain(row["word"])
                    texts[system]["empty"] += not text["text"]
            summary[name] = table | {"texts": dict(texts)}
        result[group] = summary
        print("RESULT", group, {k: v for k, v in summary.items() if k not in CONDITIONS})
        for name in CONDITIONS:
            found = summary[name]
            line = " ".join(f"{s}={t['right']}/{t['empty']}" for s, t in found["texts"].items())
            print("RESULT", group, name, {k: v for k, v in found.items() if k != "texts"}, line)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task == "fetch":
        part, parts = int(rest[3]), int(rest[4])
        entries = [entry for entry in manifest(Path(rest[0])) if entry["half"] == rest[2]]
        fetch(entries[part::parts], Path(rest[1]))
    elif task in {"cause", "second"}:
        part, parts = int(rest[2]), int(rest[3])
        entries = [entry for entry in manifest(Path(rest[0])) if entry["half"] == "cause"]
        study = cause if task == "cause" else second_look
        study(entries[part::parts], Path(rest[1]), Path(rest[4]))
    else:
        report(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
