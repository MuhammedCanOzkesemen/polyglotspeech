"""What fails with our own microphones? (experiment C2)

The result has two parts. The texts are personal data and stay with the speaker. The numbers contain
no text and no name, so they can be published.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, Recognizer
from polyglotspeech.data.conversations import SPOKEN_WORDS, replace_words
from polyglotspeech.data.recordings import ROOM, Take
from polyglotspeech.eval.errors import leading_words_lost
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.robustness import rms
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.audio import read_recording
from polyglotspeech.text import normalize


def transcribe_takes(
    takes: Iterable[Take],
    recognizers: Mapping[str, Recognizer],
    languages: Sequence[Language],
) -> list[dict[str, Any]]:
    """One row per recording, mode and language, with its texts. **Personal data.**

    Args:
        takes: The recordings. Those of other languages are left out.
        recognizers: What transcribes, by the name of the voice detection mode.
        languages: The languages that have a model. A recording in which nobody speaks is
            tried in all of them.
    """
    rows = []
    for take in takes:
        chosen = languages if take.language is None else [take.language]
        audio = read_recording(take.path.read_bytes())
        for language in (language for language in chosen if language in languages):
            for mode, recognizer in recognizers.items():
                (hypothesis,) = recognizer.recognize([audio], language)
                rows.append(
                    {
                        "id": take.id,
                        "kind": take.kind,
                        "device": take.device,
                        "moment": take.moment,
                        "language": language.value,
                        "mode": mode,
                        "seconds": audio.size / WHISPER_SAMPLE_RATE,
                        "level_dbfs": 20 * float(np.log10(max(rms(audio), 1e-9))),
                        "reference": take.reference,
                        "text": hypothesis.text,
                        "confidence": hypothesis.confidence,
                    }
                )
    return rows


def numbers(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The same result without texts, per language, kind, device and mode."""
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["language"], row["kind"], row["device"], row["mode"]].append(row)
    return [
        {
            **dict(zip(("language", "kind", "device", "mode"), key, strict=True)),
            "recordings": len(group),
            "median_level_dbfs": round(median(row["level_dbfs"] for row in group), 1),
            **(_silence(group) if key[1] == ROOM else _speech(group)),
        }
        for key, group in groups.items()
    ]


def compare_devices(
    rows: Iterable[Mapping[str, Any]], devices: tuple[str, str] = ("headset", "laptop")
) -> list[dict[str, Any]]:
    """Which microphone fails, in recordings that both made of the same moment?

    The speech is identical, so a difference comes from the microphone and its place.
    """
    moments: dict[tuple[Any, ...], dict[str, int]] = defaultdict(dict)
    for row in rows:
        language = Language(row["language"])
        reference = _words(row["reference"], language)
        if row["kind"] != ROOM and reference and row["device"] in devices:
            key = (row["language"], row["kind"], row["mode"], row["id"], tuple(row["moment"]))
            errors = word_errors(reference, _words(row["text"], language)).errors
            moments[key][row["device"]] = errors
    groups: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
    for key, errors_of in moments.items():
        if len(errors_of) == len(devices):
            groups[key[:3]].append((errors_of[devices[0]], errors_of[devices[1]]))
    return [
        {
            **dict(zip(("language", "kind", "mode"), key, strict=True)),
            "pairs": len(pairs),
            "both_right": sum(pair == (0, 0) for pair in pairs),
            f"only_{devices[0]}_wrong": sum(a > 0 and b == 0 for a, b in pairs),
            f"only_{devices[1]}_wrong": sum(a == 0 and b > 0 for a, b in pairs),
            "both_wrong": sum(min(pair) > 0 for pair in pairs),
            f"{devices[0]}_errors": sum(a for a, _ in pairs),
            f"{devices[1]}_errors": sum(b for _, b in pairs),
        }
        for key, pairs in groups.items()
    ]


def _words(text: str, language: Language) -> str:
    text = normalize(text, language)
    return replace_words(text, SPOKEN_WORDS) if language is Language.ENGLISH else text


def _silence(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    texts = (_words(row["text"], Language(row["language"])) for row in group)
    return {"with_text": sum(bool(text) for text in texts)}


def _speech(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    language = Language(group[0]["language"])
    pairs = [(_words(r["reference"], language), _words(r["text"], language)) for r in group]
    scored = [pair for pair in pairs if pair[0]]  # free speech needs a written reference first
    counts = [word_errors(reference, text) for reference, text in scored]
    # "4" and "four" are the same answer, but not the same word.
    no_digits = [
        count
        for count, pair in zip(counts, scored, strict=True)
        if not any(character.isdigit() for text in pair for character in text)
    ]
    confidences = [row["confidence"] for row in group if row["confidence"] is not None]
    return {
        "without_reference": len(pairs) - len(scored),
        "reference_words": sum(count.reference_length for count in counts),
        "substitutions": sum(count.substitutions for count in counts),
        "deletions": sum(count.deletions for count in counts),
        "insertions": sum(count.insertions for count in counts),
        "wrong_recordings": sum(count.errors > 0 for count in counts),
        "reference_words_no_digits": sum(count.reference_length for count in no_digits),
        "errors_no_digits": sum(count.errors for count in no_digits),
        "empty": sum(not text for _, text in scored),
        "first_word_lost": sum(leading_words_lost(*pair) > 0 for pair in scored),
        "median_confidence": round(median(confidences), 3) if confidences else None,
    }
