"""How the whole system behaves for its users: waiting time, and a wrongly selected language.

Unlike :mod:`polyglotspeech.eval.bench`, this times a request from the encoded recording to the
checked text, with all models loaded, languages mixed and several users at once. The rules are
fixed in docs/robustness-plan.md, section 9.
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, zip_longest
from statistics import fmean, median
from typing import Any

import numpy as np
import numpy.typing as npt
import soundfile as sf

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import SpeechPipeline, Transcription

MAX_MEDIAN_SECONDS = 1.5
MAX_P95_SECONDS = 3.0
# Without a record button the system first has to notice that the speaker has finished.
END_OF_SPEECH_SECONDS = 0.5
SHORT, MIDDLE, LONG = "under 5 s", "5 to 15 s", "15 to 30 s"
BANDS = (SHORT, MIDDLE, LONG)


@dataclass(frozen=True, slots=True)
class Request:
    """A recording as the system receives it."""

    language: Language
    recording: bytes
    audio_seconds: float

    @classmethod
    def from_audio(cls, audio: npt.NDArray[np.float32], language: Language) -> Request:
        """Encode a 16 kHz waveform as a WAV file."""
        buffer = io.BytesIO()
        sf.write(buffer, audio, WHISPER_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return cls(language, buffer.getvalue(), audio.size / WHISPER_SAMPLE_RATE)


@dataclass(frozen=True, slots=True)
class Timing:
    """How long one user waited. ``seconds`` includes waiting for other users."""

    language: Language
    audio_seconds: float
    seconds: float
    stage_seconds: dict[str, float]


def band_of(audio_seconds: float) -> str:
    """The length group of a recording."""
    if audio_seconds < 5:
        return SHORT
    return MIDDLE if audio_seconds < 15 else LONG


def choose_by_length(seconds: Sequence[float], count: int) -> list[int]:
    """Choose recordings of every length group, spread evenly over the data.

    Short and long recordings get a third each. Validation data has few of them, so all there are
    may be fewer than that; medium ones fill the rest.
    """
    members: dict[str, list[int]] = {band: [] for band in BANDS}
    for index, value in enumerate(seconds):
        members[band_of(value)].append(index)
    wanted = {band: min(count // 3, len(members[band])) for band in (SHORT, LONG)}
    wanted[MIDDLE] = min(count - sum(wanted.values()), len(members[MIDDLE]))
    return sorted(
        found[position * len(found) // wanted[band]]
        for band, found in members.items()
        for position in range(wanted[band])
    )


def alternate(groups: Iterable[Sequence[Request]]) -> list[Request]:
    """One request of every group in turn, so that the languages alternate."""
    return [r for r in chain.from_iterable(zip_longest(*groups)) if r is not None]


def serve(
    pipeline: SpeechPipeline,
    requests: Sequence[Request],
    users: int,
    repeats: int = 1,
    clock: Callable[[], float] = time.perf_counter,
) -> list[Timing]:
    """Let ``users`` send the requests; each sends the next one when the last one is answered."""
    if users <= 0 or repeats <= 0:
        raise ValueError("users and repeats must be positive integers")

    def answer(request: Request) -> Timing:
        started = clock()
        result = pipeline.transcribe(request.recording, request.language)
        waited = clock() - started
        return Timing(request.language, request.audio_seconds, waited, result.stage_seconds)

    with ThreadPoolExecutor(max_workers=users) as pool:
        return [timing for _ in range(repeats) for timing in pool.map(answer, requests)]


def _waiting(timings: Sequence[Timing]) -> dict[str, float | int]:
    seconds = [timing.seconds for timing in timings]
    p50, p95 = np.percentile(seconds, [50, 95])
    return {"requests": len(seconds), "p50": float(p50), "p95": float(p95), "max": max(seconds)}


def summarize_waiting(timings: Sequence[Timing]) -> dict[str, dict[str, Any]]:
    """Waiting times per language, never pooled: a fast language must not hide a slow one."""
    report: dict[str, dict[str, Any]] = {}
    for language in dict.fromkeys(timing.language for timing in timings):
        ours = [timing for timing in timings if timing.language is language]
        bands = {
            band: _waiting(members)
            for band in BANDS
            if (members := [t for t in ours if band_of(t.audio_seconds) == band])
        }
        overall = _waiting(ours)
        report[language.value] = {
            **overall,
            "by_length": bands,
            "mean_stage_seconds": {
                stage: fmean(timing.stage_seconds[stage] for timing in ours)
                for stage in ours[0].stage_seconds
            },
            "within_limits": {
                "record button": _within_limits(overall, 0.0),
                "hands-free": _within_limits(overall, END_OF_SPEECH_SECONDS),
            },
        }
    return report


def _within_limits(waiting: dict[str, float | int], extra: float) -> bool:
    return (
        waiting["p50"] + extra <= MAX_MEDIAN_SECONDS and waiting["p95"] + extra <= MAX_P95_SECONDS
    )


def lower_confidence_share(wrong: Sequence[float], right: Sequence[float]) -> float | None:
    """How often a clip in the wrong language has a lower confidence than one in the right one.

    1 separates them completely, 0.5 is chance. None without confidences.
    """
    if not wrong or not right:
        return None
    return fmean((w < r) + (w == r) / 2 for w in wrong for r in right)


def wrong_language_report(
    pipeline: SpeechPipeline, selected: Language, right: Sequence[bytes], wrong: Sequence[bytes]
) -> dict[str, Any]:
    """Transcribe speech in the selected language and in another one, both as ``selected``.

    The output checks were made for other failures. This only shows whether they, or a low
    confidence, happen to notice the mistake.
    """
    results = {
        name: [pipeline.transcribe(recording, selected) for recording in recordings]
        for name, recordings in (("right", right), ("wrong", wrong))
    }
    confidences = {
        name: [r.confidence for r in group if r.confidence is not None]
        for name, group in results.items()
    }
    return {
        "selected": selected.value,
        **{name: _summary(group, confidences[name]) for name, group in results.items()},
        "lower_confidence_share": lower_confidence_share(
            confidences["wrong"], confidences["right"]
        ),
    }


def _summary(results: Sequence[Transcription], confidences: Sequence[float]) -> dict[str, Any]:
    return {
        "clips": len(results),
        "clips_with_warning": sum(bool(result.warnings) for result in results),
        "median_confidence": median(confidences) if confidences else None,
        "outputs": [
            {
                "text": result.text,
                "warnings": [warning.value for warning in result.warnings],
                "confidence": result.confidence,
            }
            for result in results
        ],
    }
