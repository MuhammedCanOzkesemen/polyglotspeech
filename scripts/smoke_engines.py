"""Run the engines of experiment C3 with real models on real speech, on a CPU.

Unit tests use fakes for CTranslate2 and transcribe.cpp. This script checks what they cannot: that
the real packages accept our calls, that the pinned files exist and load, and that every engine
writes nearly the same text. It also loads Bitig and reads the Turkish MediaSpeech file. It is a
functional check on a few utterances, not an evaluation.
"""

from __future__ import annotations

import gc
import sys
import time

import jiwer

from polyglotspeech.asr.engines import ENGINES, TRANSFORMERS, load_engine
from polyglotspeech.asr.whisper import WHISPER_MODELS, Transcriber, WhisperTranscriber
from polyglotspeech.data import (
    Split,
    download_mediaspeech,
    download_split,
    iter_mediaspeech_samples,
    iter_samples,
)
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

UTTERANCES = 2
MAX_WER = 0.5  # against the reference: only lost or invented speech exceeds it
MAX_DIFFERENCE = 0.1  # against transformers: the same model must write nearly the same
TURKISH = Language.TURKISH


def _load(engine: str, name: str) -> Transcriber:
    if engine == TRANSFORMERS:
        return WhisperTranscriber.from_pretrained(WHISPER_MODELS[name], device="cpu")
    return load_engine(engine, WHISPER_MODELS[name], device="cpu")


def main() -> int:
    problems = []
    clips = list(iter_mediaspeech_samples(download_mediaspeech()))
    seconds = [clip.duration_seconds for clip in clips]
    print(f"MediaSpeech: {len(clips)} clips, {sum(seconds) / 60:.0f} min, max {max(seconds):.1f} s")
    if not 400 <= len(clips) <= 430 or max(seconds) > 30:
        problems.append("unexpected MediaSpeech data")

    path = download_split(TURKISH, Split.VALIDATION)
    samples = list(iter_samples(path, TURKISH, limit=UTTERANCES))
    audios = [sample.audio for sample in samples]
    references = [normalize(sample.raw_transcription, TURKISH) for sample in samples]
    expected: list[str] = []
    runs = [(engine, "large-v3-turbo") for engine in ENGINES]
    runs.append((TRANSFORMERS, "bitig-large-v1"))
    for engine, name in runs:
        started = time.perf_counter()
        transcriber = _load(engine, name)
        loaded = time.perf_counter()
        hypotheses = transcriber.recognize(audios, TURKISH)
        done = time.perf_counter()
        texts = [normalize(hypothesis.text, TURKISH) for hypothesis in hypotheses]
        expected = expected or texts
        wer, difference = jiwer.wer(references, texts), jiwer.wer(expected, texts)
        confidences = [h.confidence and round(h.confidence, 3) for h in hypotheses]
        print(
            f"{name} in {engine}: WER {wer:.2f}, difference to transformers {difference:.2f}, "
            f"confidences {confidences}, loaded in {loaded - started:.0f} s, "
            f"transcribed in {done - loaded:.0f} s"
        )
        if wer > MAX_WER:
            problems.append(f"{name} in {engine}: WER {wer:.2f}")
        if name == "large-v3-turbo" and difference > MAX_DIFFERENCE:
            problems.append(f"{name} in {engine} differs from transformers: {difference:.2f}")
        del transcriber
        gc.collect()

    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
