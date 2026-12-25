"""How much speech does the voice detection remove, and which settings would keep it?

Experiment C1 showed that voice detection costs accuracy in English. This script runs only the
detector, on the recordings of C1, so it needs no GPU. It compares thresholds, padding and level
control in one pass, and says what each of them lets through when nobody speaks.

What counts as speech comes from an easier version of the same recording: the clean one for
FLEURS, the headset for AMI. The texts of C1 show whether the removed seconds really cost words.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from polyglotspeech.data import (
    AMI_HEADSET,
    AMI_TABLE,
    Split,
    download_conversations,
    download_split,
    iter_conversation_samples,
    iter_samples,
    load_acoustics,
)
from polyglotspeech.eval.conditions import CONDITIONS, degrade
from polyglotspeech.eval.robustness import Audio, non_speech_clips, recorded_clips, rms
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.silero import load_network
from polyglotspeech.pipeline.speech import SileroDetector, SpeechSettings, join_segments

RATE = 16_000
C1 = Path("results/robustness-317c2f60e5d5")
SETS = ("en-fleurs", "pl-fleurs", "tr-fleurs", "ami-table")
TESTED = ("clean", "noise-5", "room-noise-10", "noise-0")
THRESHOLDS = (0.5, 0.35, 0.2, 0.1)
PADDINGS = (0.3, 0.6, 1.0)
LEVELS = (None, -20.0)  # dBFS, for the detector only
SETTINGS = tuple(product(LEVELS, THRESHOLDS, PADDINGS))
DEFAULT = (None, 0.5, 0.3)


def leveled(audio: Audio, level: float | None) -> Audio:
    """The recording at a fixed loudness, without clipping."""
    if level is None or rms(audio) == 0:
        return audio
    gain = min(10 ** (level / 20) / rms(audio), 1 / float(np.abs(audio).max()))
    return (audio * gain).astype(np.float32)


class Detection:
    """What every setting keeps of a recording. The network runs once per level."""

    def __init__(self) -> None:
        self._network = load_network()

    def masks(self, audio: Audio) -> dict[Any, Any]:
        probabilities = {level: self._network(leveled(audio, level)) for level in LEVELS}
        masks = {}
        for level, threshold, padding in SETTINGS:
            settings = SpeechSettings(threshold=threshold, padding_seconds=padding)
            found = SileroDetector(lambda _, at=level: probabilities[at], settings).detect(audio)
            mask = np.zeros(audio.size, dtype=bool)
            for piece in join_segments(found, settings):
                mask[piece.start : piece.end] = True
            masks[level, threshold, padding] = mask
        return masks

    def speech(self, audio: Audio) -> Any:
        """Where an easy recording contains speech, without padding."""
        probabilities = np.array(self._network(leveled(audio, -20.0)))
        return np.repeat(probabilities >= 0.5, 512)[: audio.size]


def recordings(name: str) -> Iterator[tuple[str, int, Audio, Audio]]:
    """Condition, row, tested recording and its easier version."""
    if name == "ami-table":
        easy = iter_conversation_samples(AMI_HEADSET, download_conversations(AMI_HEADSET))
        hard = iter_conversation_samples(AMI_TABLE, download_conversations(AMI_TABLE))
        for close, far in zip(easy, hard, strict=True):
            size = min(close.audio.size, far.audio.size)
            if close.duration_seconds >= 1:
                yield "table", far.row_index, far.audio[:size], close.audio[:size]
        return
    language = Language(name[:2])
    split = iter_samples(download_split(language, Split.VALIDATION), language)
    samples = [sample for sample in split if sample.duration_seconds <= 30]
    library = load_acoustics()
    for condition in TESTED:
        changed = degrade(samples, CONDITIONS[condition], library)
        for clean, sample in zip(samples, changed, strict=True):
            yield condition, sample.row_index, sample.audio, clean.audio


def words_lost(name: str, condition: str) -> dict[int, int]:
    """Words that disappeared in C1 when the default voice detection was switched on."""
    tr = name == "tr-fleurs"
    model = "bitig-large-v1@ctranslate2" if tr else "cohere-transcribe-2@transformers"
    part = "" if name == "ami-table" else condition
    deletions = []
    for suffix in ("", "+voice-detection"):
        path = C1 / name / f"{model}{suffix}" / part / "utterances.jsonl"
        if not path.exists():
            return {}
        lines = map(json.loads, path.read_text(encoding="utf-8").splitlines())
        deletions.append({u["row_index"]: u["words"]["deletions"] for u in lines})
    return {row: deletions[1][row] - deletions[0][row] for row in deletions[0]}


def study(name: str) -> dict[str, Any]:
    detection = Detection()
    rows: dict[str, list[dict[str, Any]]] = {}
    for condition, row, audio, easy in recordings(name):
        speech = detection.speech(easy)
        if not speech.any():
            continue
        start = int(np.argmax(speech))
        found = {}
        for setting, mask in detection.masks(audio).items():
            found[setting] = {
                "missed": float((speech & ~mask).sum()) / RATE,
                "late": not mask.any() or int(np.argmax(mask)) > start + 0.1 * RATE,
                "nothing": not mask.any(),
                "kept": float(mask.mean()),
            }
        level = 20 * np.log10(max(rms(audio), 1e-9))
        rows.setdefault(condition, []).append(
            {"row": row, "speech": float(speech.sum()) / RATE, "level": level, "found": found}
        )
    return {
        condition: {
            "recordings": len(results),
            "level_dbfs": median(r["level"] for r in results),
            "default_and_c1": _agreement(results, words_lost(name, condition)),
            "settings": [_summary(results, setting) for setting in SETTINGS],
        }
        for condition, results in rows.items()
    }


def _summary(results: list[dict[str, Any]], setting: Any) -> dict[str, Any]:
    values = [r["found"][setting] for r in results]
    return {
        "level_dbfs": setting[0],
        "threshold": setting[1],
        "padding": setting[2],
        "speech_missed": sum(v["missed"] for v in values) / sum(r["speech"] for r in results),
        "over_half_second": sum(v["missed"] > 0.5 for v in values),
        "late_start": sum(v["late"] for v in values),
        "nothing_found": sum(v["nothing"] for v in values),
        "audio_kept": sum(v["kept"] for v in values) / len(values),
    }


def _agreement(results: list[dict[str, Any]], lost: dict[int, int]) -> dict[str, Any] | None:
    """Do the texts of C1 lose words where the default settings remove speech?"""
    if not lost:
        return None
    cases = [(r["found"][DEFAULT]["missed"] > 0.5, lost[r["row"]] >= 3, r) for r in results]
    removed = [r["level"] for gone, _, r in cases if gone]
    others = [r["level"] for gone, _, r in cases if not gone]
    return {
        "speech_removed": len(removed),
        "words_lost": sum(words for _, words, _ in cases),
        "both": sum(gone and words for gone, words, _ in cases),
        "level_if_removed": median(removed) if removed else None,
        "level_of_the_others": median(others) if others else None,
    }


def study_sounds() -> dict[str, Any]:
    """Sounds without speech that every setting lets through: generated, recorded."""
    detection = Detection()
    clips = non_speech_clips() + recorded_clips(load_acoustics())
    passed = {setting: [0, 0] for setting in SETTINGS}
    for clip in clips:
        for setting, mask in detection.masks(clip.audio).items():
            passed[setting][clip.source is not None] += bool(mask.any())
    settings = [
        {"level_dbfs": s[0], "threshold": s[1], "padding": s[2], "passed": counts}
        for s, counts in passed.items()
    ]
    return {"nobody speaks": {"recordings": len(clips), "settings": settings}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[*SETS, "sounds"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = study_sounds() if args.name == "sounds" else study(args.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, part in report.items():
        print(f"== {args.name} {name}", {k: v for k, v in part.items() if k != "settings"})
        for setting in part["settings"]:
            cells = (f"{v:.4g}" if isinstance(v, float) else str(v) for v in setting.values())
            print("  ", *cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
