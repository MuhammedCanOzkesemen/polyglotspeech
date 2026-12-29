"""The public demo: the page and the models of the product on a free GPU of Hugging Face (ZeroGPU).

ZeroGPU works only with Gradio, so Gradio carries the requests here. The page, the speech detection,
the models and the checks are those of the product. scripts/build_demo.sh collects the files.
"""

from __future__ import annotations

import base64
import binascii
import os
import sys
import time
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # read while Gradio is imported

import spaces  # has to come before torch  # isort: skip
from front import Front, describe_refusal  # isort: skip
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
from polyglotspeech.web.server import (
    MAX_WAITING,
    PAGE_HEADERS,
    SPARE_SECONDS,
    describe,
    read_pages,
)
from spare import Spare

# The free time of a visitor is counted in GPU seconds, and this much must be left. A minute of
# speech needed less than 10 s on a much slower GPU. ZeroGPU asks for 1.5 times as much on the
# GPUs it has now, so a visitor is refused as soon as less than 30 s are left.
GPU_SECONDS = 20
AT_ONCE = 2  # visitors with a GPU at the same time; the others wait in a queue
GPU_PLACES = BoundedSemaphore(AT_ONCE)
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
SPARE = Spare()


def log(message: str) -> None:
    """For the owner of the demo. Never contains sound, text, an address or a token."""
    print(message, file=sys.stderr, flush=True)


def log_machine() -> None:
    """How much processor and memory the demo has. Hugging Face only says that it varies."""
    limits = [Path("/sys/fs/cgroup", name) for name in ("cpu.max", "memory.max")]
    found = [f"{path.name} {path.read_text().strip()}" for path in limits if path.is_file()]
    log(f"Machine: {os.cpu_count()} processors; limits: {', '.join(found) or 'unknown'}")


def failure(code: str, message: str) -> dict[str, Any]:
    """The page has a sentence for every code, in its own language."""
    return {"error": message, "code": code}


def without_gpu(recording: bytes, language: Language, refused: dict[str, Any]) -> dict[str, Any]:
    """The answer of the processor, or the refusal if that cannot answer either."""
    asked = time.monotonic()
    result = SPARE.transcribe(recording, language)
    if result is None:
        log("The processor cannot answer")
        return refused
    log(f"Answered without a GPU in {time.monotonic() - asked:.1f} s")
    return result


@spaces.GPU(duration=GPU_SECONDS)
def answer(recording: bytes, language: Language) -> dict[str, Any]:
    """Runs with a GPU. Never raises, because ZeroGPU would print what went wrong."""
    try:
        return describe(PIPELINE.transcribe(recording, language), NAMES[language])
    except AudioError as error:
        return failure("unusable", str(error))
    except Exception as error:
        # The message of an unknown error could contain what was said.
        log(f"The transcription failed: {type(error).__name__}")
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
    asked = time.monotonic()
    try:
        with GPU_PLACES:
            result: dict[str, Any] = answer(sound, chosen)
    except (ZeroGPUQuotaExceeded, ZeroGPUPendingCreditsExceeded) as error:
        log(f"No free time: {describe_refusal(error)}")
        refused = failure("quota", "The free GPU time is used up")
        return without_gpu(sound, chosen, refused)
    except ZeroGPUException as error:
        log(f"No GPU: {describe_refusal(error)}")
        return without_gpu(sound, chosen, failure("busy", "No GPU was free"))
    # The rest is the queue and, with a new GPU, moving the models to it. The latter is counted too.
    worked = sum(result.get("stage_seconds", {}).values())
    log(f"Answered in {time.monotonic() - asked:.1f} s, of which the models {worked:.1f} s")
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
    # Those who wait for the processor must not take the places of visitors with GPU time.
    server.api(transcribe, name="transcribe", concurrency_limit=AT_ONCE + MAX_WAITING)
    return server


if __name__ == "__main__":
    log_machine()
    # Elsewhere nobody is refused, and a computer with 16 GB has no room for all models twice.
    if os.environ.get("SPACES_ZERO_GPU") or os.environ.get("DEMO_SPARE"):
        SPARE.start(LANGUAGES)
    # Without run_history=False, Gradio would keep every recording and text in the browser.
    build().launch(run_history=False, show_error=False, ssr_mode=False, enable_monitoring=False)
