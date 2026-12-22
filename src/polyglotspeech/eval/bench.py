"""Transcription speed: real-time factor and latency.

Times only :meth:`Transcriber.transcribe` (features, generation and detokenisation) on audio
that is already decoded in memory. The ``elapsed_seconds`` of an evaluation run also includes
reading Parquet, decoding audio and scoring, so it is not a speed measurement.

``transcribe`` returns text, which forces the GPU to finish, so no explicit synchronisation is
needed. With a batch size of 1, the latencies are what a single user would wait for.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from itertools import batched
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import WHISPER_SAMPLE_RATE, Transcriber
from polyglotspeech.languages import Language


def measure_speed(
    transcriber: Transcriber,
    audios: Sequence[npt.NDArray[np.float32]],
    language: Language,
    batch_size: int = 1,
    repeats: int = 3,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Transcribe ``audios`` ``repeats`` times after an untimed warm-up batch.

    Returns:
        Real-time factor per repeat and its median (processing time / audio duration, lower is
        faster), and batch latency percentiles over all repeats.
    """
    if not audios:
        raise ValueError("No audio to measure")
    if batch_size <= 0 or repeats <= 0:
        raise ValueError("batch_size and repeats must be positive integers")
    audio_seconds = sum(audio.size for audio in audios) / WHISPER_SAMPLE_RATE
    batches = [list(batch) for batch in batched(audios, batch_size)]

    transcriber.transcribe(batches[0], language)  # first call: CUDA setup, kernel selection
    latencies: list[float] = []
    factors: list[float] = []
    for _ in range(repeats):
        elapsed = 0.0
        for batch in batches:
            started = clock()
            transcriber.transcribe(batch, language)
            latencies.append(clock() - started)
            elapsed += latencies[-1]
        factors.append(elapsed / audio_seconds)

    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        "utterances": len(audios),
        "audio_seconds": audio_seconds,
        "batch_size": batch_size,
        "repeats": repeats,
        "real_time_factor": float(np.median(factors)),
        "real_time_factor_per_repeat": factors,
        "batch_latency_seconds": {"p50": float(p50), "p95": float(p95), "max": max(latencies)},
    }
