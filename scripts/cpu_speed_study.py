"""How long does one user wait on a small machine without a GPU, and can a smaller format help?

Runs the pipeline of the product on validation recordings of different lengths, on a cut of one
second (for its time only) and on silence, and prints time, memory and word errors. The recordings
are too few for an accuracy: the errors only show whether a format breaks something.

    python scripts/cpu_speed_study.py VARIANT REPORT.json
"""

from __future__ import annotations

import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from polyglotspeech.asr.cohere import COHERE_MODELS
from polyglotspeech.asr.engines import (
    CTRANSLATE2,
    ENGINE_FILES,
    TRANSCRIBE_CPP,
    TRANSFORMERS,
    CTranslate2Transcriber,
    TranscribeCppTranscriber,
)
from polyglotspeech.asr.router import LanguageRouter
from polyglotspeech.asr.whisper import WHISPER_MODELS, Recognizer
from polyglotspeech.cli import _load_transcriber
from polyglotspeech.data import Split, download_split, iter_samples
from polyglotspeech.eval.metrics import total, word_errors
from polyglotspeech.eval.system import Request, choose_by_length
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DETECTION_SETTINGS,
    DetectionMode,
    SileroDetector,
    SpeechPipeline,
)
from polyglotspeech.text import normalize

RATE = 16_000
SENTENCES = 12
COHERE = COHERE_MODELS["cohere-transcribe-2"]
BITIG = WHISPER_MODELS["bitig-large-v1"]
VARIANTS = {
    "tr-ctranslate2-fp32": Language.TURKISH,  # the product
    "tr-ctranslate2-int8": Language.TURKISH,
    "pl-transformers-fp32": Language.POLISH,  # the product
    "pl-transcribe-cpp-f16": Language.POLISH,
    "pl-transcribe-cpp-q8": Language.POLISH,
    "en-transformers-fp32": Language.ENGLISH,  # the product
    "en-transcribe-cpp-q8": Language.ENGLISH,
    # What the public demo would hold in memory for all three languages when no GPU is free.
    "tr-together-q8": Language.TURKISH,
    "pl-together-q8": Language.POLISH,
    "en-together-q8": Language.ENGLISH,
}


def load(variant: str) -> Recognizer:
    form = variant.split("-", 1)[1]
    if form == "together-q8":
        cohere, bitig = load("pl-transcribe-cpp-q8"), load("tr-ctranslate2-int8")
        together = {Language.POLISH: cohere, Language.ENGLISH: cohere, Language.TURKISH: bitig}
        return LanguageRouter(together)
    if form == "ctranslate2-int8":
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import WhisperProcessor

        files = ENGINE_FILES[CTRANSLATE2][BITIG]
        root = snapshot_download(
            files.spec.repo_id, revision=files.spec.revision, allow_patterns=[f"{files.path}/*"]
        )
        processor = WhisperProcessor.from_pretrained(
            BITIG.repo_id, revision=BITIG.revision, trust_remote_code=False
        )
        path = str(Path(root) / files.path)
        model = ctranslate2.models.Whisper(path, device="cpu", compute_type="int8")
        return CTranslate2Transcriber(model, processor, files.spec, "cpu", "int8")
    if form == "transcribe-cpp-q8":
        files = ENGINE_FILES[TRANSCRIBE_CPP][COHERE]
        small = replace(files, path="cohere-transcribe-2.0-Q8_0.gguf")
        return TranscribeCppTranscriber.from_pretrained(small, COHERE, "cpu")
    engine = {
        "ctranslate2-fp32": CTRANSLATE2,
        "transcribe-cpp-f16": TRANSCRIBE_CPP,
        "transformers-fp32": TRANSFORMERS,
    }[form]
    model_spec = BITIG if engine == CTRANSLATE2 else COHERE
    return _load_transcriber("cpu", None, model_spec, None, engine)


def main() -> int:
    variant, output = sys.argv[1], Path(sys.argv[2])
    language = VARIANTS[variant]
    samples = list(iter_samples(download_split(language, Split.VALIDATION), language, limit=120))
    chosen = [
        samples[i] for i in choose_by_length([s.duration_seconds for s in samples], SENTENCES)
    ]
    started = time.perf_counter()
    recognizer = load(variant)
    detector = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.ANSWERS])
    pipeline = SpeechPipeline(recognizer, detector)
    loading = time.perf_counter() - started

    middle = chosen[0].audio.size // 2
    clips = [
        ("silence", np.zeros(5 * RATE, dtype=np.float32), None),
        ("one second", chosen[0].audio[middle - RATE // 2 : middle + RATE // 2], None),
        *(("sentence", sample.audio, sample.raw_transcription) for sample in chosen),
    ]
    pipeline.transcribe(Request.from_audio(chosen[0].audio, language).recording, language)
    rows: list[dict[str, Any]] = []
    counts = []
    for kind, audio, reference in clips:
        request = Request.from_audio(audio, language)
        begin = time.perf_counter()
        result = pipeline.transcribe(request.recording, language)
        seconds = time.perf_counter() - begin
        row = {
            "kind": kind,
            "audio_seconds": round(request.audio_seconds, 2),
            "seconds": round(seconds, 2),
            "text": result.text,
        }
        if reference is not None:
            errors = word_errors(normalize(reference, language), normalize(result.text, language))
            counts.append(errors)
            row |= {"errors": errors.errors, "words": errors.reference_length}
        rows.append(row)
        print(*row.values(), sep=" | ", flush=True)
    errors = total(counts)
    report = {
        "variant": variant,
        "loading_seconds": round(loading, 1),
        "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        "errors": errors.errors,
        "words": errors.reference_length,
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("RESULT", {key: value for key, value in report.items() if key != "rows"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
