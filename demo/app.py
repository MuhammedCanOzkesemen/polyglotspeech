"""The public demo: the page and the models of the product on a free GPU of Hugging Face (ZeroGPU).

ZeroGPU works only with Gradio, so Gradio carries the requests here. The page, the speech detection,
the models and the checks are those of the product. scripts/build_demo.sh collects the files.
"""

from __future__ import annotations

import base64
import binascii
import os
import sys
from pathlib import Path
from typing import Any

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # read while Gradio is imported

import spaces  # has to come before torch  # isort: skip
from front import Front  # isort: skip
from gradio import Server
from spaces.zero import (
    ZeroGPUException,
    ZeroGPUPendingCreditsExceeded,
    ZeroGPUQuotaExceeded,
)
from starlette.middleware import Middleware

from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
from polyglotspeech.asr.router import LanguageRouter
from polyglotspeech.asr.whisper import WHISPER_MODELS, WhisperTranscriber
from polyglotspeech.eval.run import installed_commit
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DEFAULT_LIMITS,
    DETECTION_SETTINGS,
    AudioError,
    DetectionMode,
    SileroDetector,
    SpeechPipeline,
)
from polyglotspeech.web.server import PAGE_HEADERS, SPARE_SECONDS, describe, read_pages

# The free time of a visitor is counted in GPU seconds, and this much must be left. A minute of
# speech needed less than 10 s on a much slower GPU.
GPU_SECONDS = 20
AT_ONCE = 2  # visitors with a GPU at the same time; the others wait in a queue
# A test on a computer with 16 GB can only load one of the two models.
LANGUAGES = [Language(code) for code in os.environ.get("DEMO_LANGUAGES", "pl en tr").split()]


def load() -> tuple[SpeechPipeline, dict[Language, str]]:
    """The models of the product. On ZeroGPU they are prepared for the GPU while the demo starts."""
    recognizers: dict[Language, Any] = {}
    if {Language.POLISH, Language.ENGLISH} & set(LANGUAGES):
        cohere = CohereTranscriber.from_pretrained(COHERE_MODELS["cohere-transcribe-2"])
        recognizers |= {Language.POLISH: cohere, Language.ENGLISH: cohere}
    if Language.TURKISH in LANGUAGES:
        # The product runs the same weights in CTranslate2; both have a WER of 5.90%.
        bitig = WhisperTranscriber.from_pretrained(WHISPER_MODELS["bitig-large-v1"])
        recognizers[Language.TURKISH] = bitig
    recognizers = {language: recognizers[language] for language in LANGUAGES}
    detector = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.ANSWERS])
    names = {language: model.model.repo_id for language, model in recognizers.items()}
    return SpeechPipeline(LanguageRouter(recognizers), detector), names


PIPELINE, NAMES = load()


def failure(code: str, message: str) -> dict[str, Any]:
    """The page has a sentence for every code, in its own language."""
    return {"error": message, "code": code}


@spaces.GPU(duration=GPU_SECONDS)
def answer(recording: bytes, language: Language) -> dict[str, Any]:
    """Runs with a GPU. Never raises, because ZeroGPU would print what went wrong."""
    try:
        return describe(PIPELINE.transcribe(recording, language), NAMES[language])
    except AudioError as error:
        return failure("unusable", str(error))
    except Exception as error:
        # The message of an unknown error could contain what was said.
        print(f"The transcription failed: {type(error).__name__}", file=sys.stderr)
        return failure("failed", "The transcription failed")


def transcribe(recording: str, language: str) -> dict[str, Any]:
    """Transcribe a WAV recording, given in base64."""
    chosen = next((x for x in LANGUAGES if x.value == language), None)
    if chosen is None:
        return failure("language", "This language is not available")
    try:
        sound = base64.b64decode(recording, validate=True)
    except (binascii.Error, ValueError):
        return failure("unusable", "The recording is not base64")
    if len(sound) > DEFAULT_LIMITS.max_bytes:
        return failure("too_large", "The recording is too large")
    try:
        result: dict[str, Any] = answer(sound, chosen)
    except (ZeroGPUQuotaExceeded, ZeroGPUPendingCreditsExceeded):
        return failure("quota", "The free GPU time is used up")
    except ZeroGPUException as error:
        print(f"No GPU: {type(error).__name__}", file=sys.stderr)
        return failure("busy", "No GPU was free")
    return result


def pages() -> dict[str, tuple[bytes, str]]:
    """The page of the product, with the connection to Gradio."""
    here = Path(__file__).parent
    kind = "text/javascript; charset=utf-8"
    ours = ("connection.js", "gradio.js")
    files = read_pages() | {f"/{name}": ((here / name).read_bytes(), kind) for name in ours}
    # The privacy page and the others have to be those of the code that runs, not of a later one.
    if commit := installed_commit():
        page, kind = files["/"]
        files["/"] = (page.replace(b"/blob/main/", f"/blob/{commit}/".encode()), kind)
    return files


def build() -> Server:
    """The whole demo as one application."""
    settings = {
        "languages": [language.value for language in LANGUAGES],
        "max_seconds": DEFAULT_LIMITS.max_seconds - SPARE_SECONDS,
        "models": NAMES,
        "device": "ZeroGPU" if os.environ.get("SPACES_ZERO_GPU") else "CPU",
    }
    front = Middleware(
        Front,
        pages=pages(),
        settings=settings,
        headers=PAGE_HEADERS,
        max_bytes=DEFAULT_LIMITS.max_bytes * 4 // 3 + 1024,
    )
    server = Server(middleware=[front], docs_url=None, redoc_url=None, openapi_url=None)
    server.api(transcribe, name="transcribe", concurrency_limit=AT_ONCE)
    return server


if __name__ == "__main__":
    # Without run_history=False, Gradio would keep every recording and text in the browser.
    build().launch(run_history=False, show_error=False, ssr_mode=False, enable_monitoring=False)
