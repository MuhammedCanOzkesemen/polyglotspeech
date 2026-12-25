"""Why do short answers disappear, and what would keep them?

The gate of experiment C1b drops about a quarter of the utterances under one second. This script
compares settings of the detector on short answers in three languages and on sounds without speech
(``detect``), and shows what the models write for the same answers (``texts``). A CPU is enough.

Data: the dev split of the Multilingual Spoken Words Corpus (CC BY 4.0), and the segments of AMI and
EdAcc under one second. The corpus cuts words out of sentences, so they are shorter and less clear
than an answer to a question. It is used to compare settings, not to measure accuracy.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.whisper import WHISPER_MODELS, Recognizer
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import (
    AMI_TABLE,
    EDACC,
    download_conversations,
    iter_conversation_samples,
    load_acoustics,
)
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.eval.conditions import add_waiting
from polyglotspeech.eval.robustness import Audio, non_speech_clips, recorded_clips
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.silero import load_network
from polyglotspeech.pipeline.speech import SileroDetector, SpeechSettings, at_level
from polyglotspeech.text.normalize import normalize

RATE = 16_000
REPO_ID = "MLCommons/ml_spoken_words"
REVISION = "0bc9df68e92fd6bb54176bf7eb29e2b9e97cb218"
ARCHIVES = {"pl": 1, "tr": 1, "en": 12}
WORDS = {
    "pl": ("tak", "nie", "dobrze", "dziękuję"),
    "tr": ("evet", "hayır", "tamam", "yok"),
    "en": ("yes", "no", "okay", "right"),
}
PER_WORD = 150
TEXTS_PER_WORD = 10
LEVEL = -20.0  # what the detector hears in the gate
THRESHOLDS = (0.5, 0.35, 0.2)
SHORTEST = (0.25, 0.1, 0.03)  # seconds of speech that count
SILENCE = (0.0, 0.5)  # seconds added on both sides, for the detector only
SETTINGS = tuple(product(SILENCE, THRESHOLDS, SHORTEST))


@dataclass(frozen=True)
class Answer:
    word: str
    audio: Audio


def without_padding(audio: Audio) -> Audio:
    """The corpus fills clips up to one second with zeros."""
    used = np.flatnonzero(np.abs(audio) > 1e-4)
    return audio[used[0] : used[-1] + 1] if used.size else audio[:0]


def corpus_words(language: str) -> list[Answer]:
    found: dict[str, list[Answer]] = {word: [] for word in WORDS[language]}
    for number in range(ARCHIVES[language]):
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=f"data/wav/{language}/dev/audio/{number}.tar.gz",
            repo_type="dataset",
            revision=REVISION,
        )
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                name = unicodedata.normalize("NFC", Path(member.name).name)
                answers = found.get(name.split("_common_voice_")[0])
                if answers is None or len(answers) >= PER_WORD:
                    continue
                file = archive.extractfile(member)
                if file is None:
                    continue
                audio, rate = sf.read(io.BytesIO(file.read()), dtype="float32")
                if rate != RATE or audio.ndim != 1:
                    raise ValueError(f"{name}: {rate} Hz, {audio.ndim} dimensions")
                audio = without_padding(audio)
                if audio.size:
                    answers.append(Answer(name.split("_common_voice_")[0], audio))
        Path(path).resolve().unlink()  # up to 800 MB each
        if all(len(answers) >= PER_WORD for answers in found.values()):
            break
    return [answer for answers in found.values() for answer in answers]


def conversation_words(name: str) -> list[Answer]:
    source = {"ami-table": AMI_TABLE, "edacc": EDACC}[name]
    samples = iter_conversation_samples(source, download_conversations(source))
    return [
        Answer(normalize(sample.raw_transcription, Language.ENGLISH), sample.audio)
        for sample in samples
        if sample.duration_seconds < 1
    ]


def versions(answers: list[Answer], library: AcousticLibrary) -> Iterator[tuple[str, int, Answer]]:
    """As cut, and as a button records it: in a quiet room, with time before and after."""
    for number, answer in enumerate(answers):
        yield "cut", number, answer
        rng = np.random.default_rng([2025, number])
        yield "waiting", number, Answer(answer.word, add_waiting(answer.audio, library, rng))


class Gate:
    """Which settings hear speech. The network runs once per recording and added silence."""

    def __init__(self) -> None:
        self._network = load_network()

    def open(self, audio: Audio) -> dict[Any, bool]:
        result = {}
        for silence in SILENCE:
            around = np.zeros(round(silence * RATE), dtype=np.float32)
            heard = np.concatenate([around, at_level(audio, LEVEL), around])
            probabilities = self._network(heard)
            for threshold, shortest in product(THRESHOLDS, SHORTEST):
                settings = SpeechSettings(threshold=threshold, min_speech_seconds=shortest)
                detector = SileroDetector(lambda _, p=probabilities: p, settings)
                result[silence, threshold, shortest] = bool(detector.detect(heard))
        return result


def _settings(counts: Counter[Any]) -> list[dict[str, Any]]:
    keys = ("added_silence", "threshold", "shortest_speech")
    return [{**dict(zip(keys, s, strict=True)), "open": counts[s]} for s in SETTINGS]


def detect(name: str, library: AcousticLibrary) -> dict[str, Any]:
    gate = Gate()
    if name == "sounds":
        clips = non_speech_clips() + recorded_clips(library)
        passed: dict[str, Counter[Any]] = {"generated": Counter(), "recorded": Counter()}
        for clip in clips:
            kind = "recorded" if clip.source else "generated"
            passed[kind].update(s for s, heard in gate.open(clip.audio).items() if heard)
        total = Counter("recorded" if clip.source else "generated" for clip in clips)
        return {k: {"clips": total[k], "settings": _settings(c)} for k, c in passed.items()}
    answers = corpus_words(name) if name in WORDS else conversation_words(name)
    heard: dict[str, Counter[Any]] = {"cut": Counter(), "waiting": Counter()}
    words: dict[str, Counter[str]] = {"cut": Counter(), "waiting": Counter()}
    for version, _, answer in versions(answers, library):
        opened = gate.open(answer.audio)
        heard[version].update(s for s, is_open in opened.items() if is_open)
        words[version].update([answer.word] if opened[0.0, 0.5, 0.25] else [])
    totals = Counter(answer.word for answer in answers)
    return {
        version: {
            "clips": len(answers),
            "median_seconds": median(answer.audio.size / RATE for answer in answers),
            "words_open_today": {
                word: [words[version][word], count] for word, count in totals.most_common(8)
            },
            "settings": _settings(counts),
        }
        for version, counts in heard.items()
    }


def texts(name: str, library: AcousticLibrary) -> dict[str, Any]:
    """What the models of system B write if the gate lets every answer through."""
    language = Language(name)
    turkish = language is Language.TURKISH
    model = WHISPER_MODELS["bitig-large-v1"] if turkish else COHERE_MODELS["cohere-transcribe-2"]
    engine = "ctranslate2" if turkish else "transformers"
    recognizer: Recognizer = _load_transcriber(None, None, model, None, engine)
    chosen: list[Answer] = []
    answers = corpus_words(name)
    for word in WORDS[name]:
        chosen += [answer for answer in answers if answer.word == word][:TEXTS_PER_WORD]
    rows: dict[str, list[dict[str, Any]]] = {"cut": [], "waiting": []}
    for version, _, answer in versions(chosen, library):
        result = recognizer.recognize([answer.audio], language)[0]
        rows[version].append(
            {
                "word": answer.word,
                "text": result.text,
                "right": normalize(result.text, language) == normalize(answer.word, language),
                "confidence": result.confidence,
            }
        )
    return {
        version: {"clips": len(part), "right": sum(row["right"] for row in part), "rows": part}
        for version, part in rows.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["detect", "texts"])
    parser.add_argument("name", choices=[*WORDS, "ami-table", "edacc", "sounds"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = (detect if args.task == "detect" else texts)(args.name, load_acoustics())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    args.output.write_text(text + "\n", encoding="utf-8")
    for version, part in report.items():
        print(f"== {args.name} {version}", {k: v for k, v in part.items() if not _long(v)})
        for row in part.get("settings", part.get("rows", [])):
            print("  ", *row.values())
    return 0


def _long(value: object) -> bool:
    return isinstance(value, list)


if __name__ == "__main__":
    sys.exit(main())
