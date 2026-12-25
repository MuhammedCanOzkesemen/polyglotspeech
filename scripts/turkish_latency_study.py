"""Why is Turkish slow without a GPU, and what would make it fast without more invented text?

In the voice trial, one Turkish recording took 17 to 21 s and typing became the name of a subtitle
maker. Whisper always computes a window of 30 s, also for one word. This script measures, on a
processor:

- ``bitig-…``: the model of the product in CTranslate2, in 32 or 8 bits, with the whole window
  (``30``) or only as much as the recording needs (``fit``)
- ``cpp-…``: the same model in whisper.cpp, in 8 or 5 bits (``WHISPER_CLI`` names the program)
- ``seda-…``: a small streaming transducer in sherpa-onnx (C++), in its three modes. It is
  CC BY-SA 4.0 and only a candidate.

Every variant hears the same sentences, short answers, and sounds without speech. The sounds go to
the model directly, so they show what happens after a mistake of the detector.

    python scripts/turkish_latency_study.py VARIANT REPORT.jsonl [SENTENCES]
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download
from short_answers_study import corpus_words
from silence_study import SOUND_SECONDS, everyday_sounds, recorded, room, scaled

from polyglotspeech.asr.engines import CTRANSLATE2, ENGINE_FILES
from polyglotspeech.asr.whisper import WHISPER_MODELS
from polyglotspeech.data import (
    Split,
    download_mediaspeech,
    download_split,
    iter_mediaspeech_samples,
    iter_samples,
    load_acoustics,
)
from polyglotspeech.eval.metrics import word_errors
from polyglotspeech.eval.robustness import Audio
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

RATE = 16_000
TURKISH = Language.TURKISH
BITIG = WHISPER_MODELS["bitig-large-v1"]
SEDA = ("atasoglu/seda-v0.2", "032365c4fbe10411e3ae367b5f2e8eabb0711a82")
VARIANTS = (
    "bitig-fp32-30",
    "bitig-int8-30",
    "bitig-fp32-fit",
    "bitig-int8-fit",
    "cpp-q8_0-30",
    "cpp-q8_0-fit",
    "cpp-q5_0-fit",
    "seda-fast",
    "seda-balanced",
    "seda-final",
)
THREADS = 4
EXTRA_SECONDS = 1.0  # of silence that "fit" keeps after the recording
SHORTEST_SECONDS = 3.0
ANSWERS_PER_WORD = 10
SOUNDS = 48
Result = dict[str, Any]


def clips(sentences: int) -> Iterator[tuple[str, str, Audio, str]]:
    """Kind, name, audio, and what was said."""
    samples = list(iter_samples(download_split(TURKISH, Split.VALIDATION), TURKISH))
    count = min(sentences, len(samples))
    for number in range(count):
        sample = samples[number * len(samples) // count]
        yield "sentence", str(sample.row_index), sample.audio, sample.raw_transcription
    broadcast = list(iter_mediaspeech_samples(download_mediaspeech()))
    count = min(sentences // 2, len(broadcast))
    for number in range(count):
        clip = broadcast[number * len(broadcast) // count]
        yield "broadcast", str(clip.row_index), clip.audio, clip.raw_transcription
    library = load_acoustics()
    used: dict[str, int] = {}
    for number, answer in enumerate(corpus_words("tr")):
        used[answer.word] = used.get(answer.word, 0) + 1
        if used[answer.word] <= ANSWERS_PER_WORD:
            # As the pipeline cuts it: with 0.3 s of a quiet room on both sides.
            side = round(0.3 * RATE)
            audio = room(library, number, -62.0, answer.audio.size + 2 * side)
            audio[side : side + answer.audio.size] += scaled(answer.audio, -42.0)
            yield "answer", f"{answer.word}-{number}", recorded(audio), answer.word
    sounds = list(everyday_sounds())
    for number in range(SOUNDS):
        name, sound = sounds[number * len(sounds) // SOUNDS]
        audio = scaled(sound[: round(SOUND_SECONDS * RATE)], -40.0)
        yield "sound", f"{name}-{number}", recorded(audio), ""


def window_seconds(audio: Audio, window: str) -> float:
    if window == "30":
        return 30.0
    return min(30.0, max(SHORTEST_SECONDS, audio.size / RATE + EXTRA_SECONDS))


def bitig(precision: str, window: str) -> Callable[[Audio], Result]:
    import ctranslate2
    from transformers import WhisperProcessor

    files = ENGINE_FILES[CTRANSLATE2][BITIG]
    root = snapshot_download(
        files.spec.repo_id, revision=files.spec.revision, allow_patterns=[f"{files.path}/*"]
    )
    processor = WhisperProcessor.from_pretrained(
        BITIG.repo_id, revision=BITIG.revision, trust_remote_code=False
    )
    model = ctranslate2.models.Whisper(
        str(Path(root) / files.path),
        device="cpu",
        compute_type={"fp32": "float32", "int8": "int8"}[precision],
        intra_threads=THREADS,
    )
    prompt = processor.tokenizer.convert_tokens_to_ids(
        ["<|startoftranscript|>", "<|tr|>", "<|transcribe|>", "<|notimestamps|>"]
    )

    def transcribe(audio: Audio) -> Result:
        features = processor.feature_extractor(
            audio, sampling_rate=RATE, return_tensors="np"
        ).input_features
        frames = 2 * math.ceil(window_seconds(audio, window) * 50)
        part = np.ascontiguousarray(features[:, :, :frames], dtype=np.float32)
        begin = time.perf_counter()
        encoded = model.encode(ctranslate2.StorageView.from_array(part))
        encoding = time.perf_counter() - begin
        result = model.generate(
            encoded, [prompt], beam_size=1, return_scores=True, return_no_speech_prob=True
        )[0]
        tokens = result.sequences_ids[0]
        mean = result.scores[0] * len(tokens) / (len(tokens) + 1)
        return {
            "text": processor.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            "confidence": round(math.exp(mean), 3) if tokens else None,
            "no_speech": round(result.no_speech_prob, 4),
            "encoding": round(encoding, 2),
        }

    return transcribe


def whisper_cpp(form: str, window: str) -> Callable[[Audio], Result]:
    program = os.environ["WHISPER_CLI"]
    path = hf_hub_download(
        BITIG.repo_id, f"ggml/ggml-bitig-large-v1.0-{form}.bin", revision=BITIG.revision
    )
    folder = Path(tempfile.mkdtemp())

    def transcribe(audio: Audio) -> Result:
        wav = folder / "clip.wav"
        sf.write(wav, audio, RATE, subtype="PCM_16")
        context = math.ceil(window_seconds(audio, window) * 50)
        command = [program, "-m", path, "-f", str(wav), "-l", "tr", "-t", str(THREADS)]
        command += ["-bs", "1", "-bo", "1", "-nf", "-nt", "-ac", str(context)]
        done = subprocess.run(command, capture_output=True, check=True)  # noqa: S603
        log = done.stderr.decode("utf-8", "replace")
        times = {n: float(v) / 1000 for n, v in re.findall(r"(\w+) time =\s+([\d.]+) ms", log)}
        return {
            "text": done.stdout.decode("utf-8", "replace").strip(),
            "encoding": round(times.get("encode", 0.0), 2),
            # A server keeps the model in memory, so loading does not count.
            "seconds": round(times["total"] - times["load"], 2),
        }

    return transcribe


def seda(mode: str) -> Callable[[Audio], Result]:
    import sherpa_onnx

    folder, chunk = {"fast": ("c32/", 0.64), "balanced": ("", 1.28), "final": ("final/", 5.12)}[
        mode
    ]
    root = Path(snapshot_download(SEDA[0], revision=SEDA[1]))
    options: dict[str, Any] = {"decoding_method": "greedy_search"}
    if mode != "fast":
        options = {
            "decoding_method": "modified_beam_search",
            "max_active_paths": 8 if mode == "final" else 4,
            "lm": str(root / "lm/rnnlm.int8.onnx"),
            "lm_scale": 0.6,
            "lodr_fst": str(root / "lm/2gram.fst"),
            "lodr_scale": -0.5,
        }
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(root / "tokens.txt"),
        encoder=str(root / f"{folder}encoder.int8.onnx"),
        decoder=str(root / f"{folder}decoder.onnx"),
        joiner=str(root / f"{folder}joiner.int8.onnx"),
        num_threads=1,
        **options,
    )

    def transcribe(audio: Audio) -> Result:
        stream = recognizer.create_stream()
        stream.accept_waveform(RATE, audio)
        # Only whole chunks are decoded, so the last word needs silence after it.
        stream.accept_waveform(RATE, np.zeros(round((chunk + 0.6) * RATE), dtype=np.float32))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return {"text": recognizer.get_result(stream).strip()}

    return transcribe


def main() -> int:
    variant, output = sys.argv[1], Path(sys.argv[2])
    if variant not in VARIANTS:
        raise SystemExit(f"one of {', '.join(VARIANTS)}")
    family, *parts = variant.split("-")
    load = {"bitig": bitig, "cpp": whisper_cpp, "seda": seda}[family]
    transcribe = load(*parts)
    warmed = False
    rows = []
    for kind, name, audio, reference in clips(int(sys.argv[3]) if len(sys.argv) > 3 else 40):
        if not warmed:
            transcribe(audio)
            warmed = True
        begin = time.perf_counter()
        result = transcribe(audio)
        elapsed = time.perf_counter() - begin
        row: Result = {
            "kind": kind,
            "name": name,
            "audio_seconds": round(audio.size / RATE, 2),
            "seconds": round(elapsed, 2),
        }
        row |= result
        said, written = normalize(reference, TURKISH), normalize(result["text"], TURKISH)
        if said:
            errors = word_errors(said, written)
            row |= {"errors": errors.errors, "words": errors.reference_length}
        else:
            row["invented"] = len(written.split())
        rows.append(row | {"reference": reference})
        if kind in ("answer", "sound"):
            print(kind, name, *result.values(), sep=" | ", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    for kind in ("sentence", "broadcast", "answer", "sound"):
        part = [row for row in rows if row["kind"] == kind]
        times = sorted(row["seconds"] for row in part)
        words = sum(row.get("words", 0) for row in part)
        summary = {
            "clips": len(part),
            "median_audio": median(row["audio_seconds"] for row in part),
            "median_seconds": median(times),
            "slow_seconds": times[int(0.95 * (len(times) - 1))],
            "wer": round(100 * sum(r.get("errors", 0) for r in part) / words, 1) if words else None,
            "right": sum(row.get("errors") == 0 for row in part),
            "with_text": sum(bool(row["text"]) for row in part),
        }
        print("RESULT", variant, kind, summary, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
