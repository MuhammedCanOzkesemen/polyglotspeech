"""Would language detection notice that the wrong language is selected? (experiment C1)

The check raises an alarm if another of our languages is more likely than the selected one. It
needs no confidence, so it works with every engine, and it can tell the user which language it was.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE
from polyglotspeech.languages import Language

Detect = Callable[[Sequence[npt.NDArray[np.float32]]], list[dict[Language, float]]]

MIN_NOTICED = 0.95
MAX_FALSE_ALARMS_CLEAN = 0.02
MAX_FALSE_ALARMS_DIFFICULT = 0.05


def check_language(
    detect: Detect, recordings: Iterable[npt.NDArray[np.float32]], spoken: Language
) -> dict[str, Any]:
    """Detect the language of recordings one by one, as in use, and count both mistakes.

    ``noticed`` tells for every wrongly selected language how often the check raises an alarm.
    """
    outputs: list[Mapping[Language, float]] = []
    lengths = []
    seconds = []
    for audio in recordings:
        start = time.perf_counter()
        outputs += detect([audio])
        seconds.append(time.perf_counter() - start)
        lengths.append(round(audio.size / WHISPER_SAMPLE_RATE, 2))
    if not outputs:
        raise ValueError("No recordings to check")
    detected = [max(output, key=output.__getitem__) for output in outputs]
    return {
        "spoken": spoken.value,
        "recordings": len(outputs),
        "false_alarms": sum(language != spoken for language in detected) / len(outputs),
        "noticed": {
            selected.value: sum(language != selected for language in detected) / len(outputs)
            for selected in Language
            if selected != spoken
        },
        "median_seconds": median(seconds),
        "outputs": [
            {
                "audio_seconds": length,
                **{language.value: round(value, 4) for language, value in output.items()},
            }
            for length, output in zip(lengths, outputs, strict=True)
        ],
    }


def passes(clean: Sequence[Mapping[str, Any]], difficult: Sequence[Mapping[str, Any]]) -> bool:
    """The rule of docs/robustness-plan.md, section 10, for one detector."""
    return (
        all(share >= MIN_NOTICED for r in (*clean, *difficult) for share in r["noticed"].values())
        and all(report["false_alarms"] <= MAX_FALSE_ALARMS_CLEAN for report in clean)
        and all(report["false_alarms"] <= MAX_FALSE_ALARMS_DIFFICULT for report in difficult)
    )
