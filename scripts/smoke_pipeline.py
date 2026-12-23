"""Run the complete pipeline with real models on real speech, on a CPU.

Unit tests are offline and use a fake speech model. This script checks what they cannot: that
Silero VAD finds real speech between silence and that Whisper receives it. It uses Whisper-small
and two FLEURS validation utterances per language. It is a functional check, not an evaluation.
"""

from __future__ import annotations

import io
import sys

import jiwer
import numpy as np
import soundfile as sf

from polyglotspeech.asr.whisper import WHISPER_MODELS, WhisperTranscriber
from polyglotspeech.data import Split, download_split, iter_samples
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import SileroDetector, SpeechPipeline
from polyglotspeech.text import normalize

UTTERANCES = 2
SILENCE_SECONDS = 5.0
MAX_WER = 0.5  # far above Whisper-small's WER; only lost or invented speech exceeds it


def _wav(audio: np.ndarray, rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def main() -> int:
    transcriber = WhisperTranscriber.from_pretrained(WHISPER_MODELS["small"], device="cpu")
    pipeline = SpeechPipeline(transcriber, SileroDetector.load())
    problems = []

    silence = _wav(np.zeros(5 * 16_000, dtype=np.float32), 16_000)
    silent = pipeline.transcribe(silence, Language.TURKISH)
    if silent.speech_found or silent.text:
        problems.append("silence produced text")

    for language in Language:
        path = download_split(language, Split.VALIDATION)
        for sample in iter_samples(path, language, limit=UTTERANCES):
            pause = np.zeros(int(SILENCE_SECONDS * sample.sample_rate), dtype=np.float32)
            recording = _wav(np.concatenate([pause, sample.audio, pause]), sample.sample_rate)
            result = pipeline.transcribe(recording, language)
            reference = normalize(sample.raw_transcription, language)
            wer = jiwer.wer(reference, normalize(result.text, language) or "-")
            times = ", ".join(f"{k} {v:.2f} s" for k, v in result.stage_seconds.items())
            print(
                f"{language} row {sample.row_index}: WER {wer:.2f}, "
                f"speech {result.speech_seconds:.1f} of {result.audio_seconds:.1f} s, "
                f"pieces {result.pieces}, warnings {list(map(str, result.warnings))}, {times}"
            )
            if wer > MAX_WER:
                problems.append(f"{language} row {sample.row_index}: WER {wer:.2f}")
            if result.speech_seconds > sample.duration_seconds + 1.5:
                problems.append(f"{language} row {sample.row_index}: silence was not removed")

    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
