"""A small web server for one team: it serves the page and transcribes recordings.

It uses only the standard library. A recording stays in memory until its answer is sent. Neither
audio nor text is written to a file or a log. There is no login, so it listens on this computer
unless told otherwise; anything public needs a proxy with TLS and access control in front of it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from threading import BoundedSemaphore
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DEFAULT_LIMITS,
    AudioError,
    AudioLimits,
    SpeechPipeline,
    Transcription,
)

# Texts under it are marked. Experiment C1 chose 0.89 to 0.95 per data set for clearly wrong texts.
# It does not find single wrong words: 293 of 297 such texts are above it. So the page never shows
# the number, and always asks the user to read the text.
UNCERTAIN_BELOW = 0.9
SPARE_SECONDS = 1.0  # the page stops this long before the limit, because its clock is not exact
MAX_WAITING = 4  # requests that may be read, or wait for a model, at the same time
_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/texts.js": ("texts.js", "text/javascript; charset=utf-8"),
    "/capture.js": ("capture.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Permissions-Policy": "microphone=(self)",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


class TranscriptionServer(ThreadingHTTPServer):
    """Answers with one pipeline, whose models take turns (see ``LanguageRouter``)."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        pipeline: SpeechPipeline,
        languages: Sequence[Language],
        limits: AudioLimits = DEFAULT_LIMITS,
        models: Mapping[Language, str] | None = None,
    ) -> None:
        """``models`` are names for the page, which tells how a text was made."""
        folder = resources.files("polyglotspeech.web")
        self.pages = {
            path: (folder.joinpath(name).read_bytes(), kind)
            for path, (name, kind) in _FILES.items()
        }
        self.pipeline = pipeline
        self.languages = tuple(languages)
        self.limits = limits
        self.models = dict(models or {})
        self.places = BoundedSemaphore(MAX_WAITING)
        super().__init__(address, _Handler)


def describe(result: Transcription, model: str | None = None) -> dict[str, Any]:
    """What the page needs to know. The confidence itself is left out on purpose."""
    confidence = result.confidence
    return {
        "text": result.text,
        "speech_found": result.speech_found,
        "warnings": [warning.value for warning in result.warnings],
        "uncertain": confidence is not None and confidence < UNCERTAIN_BELOW,
        "model": model,
        "audio_seconds": round(result.audio_seconds, 2),
        "speech_seconds": round(result.speech_seconds, 2),
        "stage_seconds": {name: round(value, 3) for name, value in result.stage_seconds.items()},
    }


class _Handler(BaseHTTPRequestHandler):
    server: TranscriptionServer
    timeout: ClassVar[int] = 30  # seconds without any data from the browser
    server_version = "PolyglotSpeech"
    sys_version = ""

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/settings":
            settings = {
                "languages": [language.value for language in self._languages],
                "max_seconds": self.server.limits.max_seconds - SPARE_SECONDS,
            }
            self._send_json(HTTPStatus.OK, settings)
        elif path in self.server.pages:
            self._send(HTTPStatus.OK, *self.server.pages[path])
        else:
            self._fail(HTTPStatus.NOT_FOUND, "not_found", "There is no such page")

    def do_POST(self) -> None:
        address = urlsplit(self.path)
        if address.path != "/api/transcribe":
            self._fail(HTTPStatus.NOT_FOUND, "not_found", "There is no such page")
            return
        # Another website cannot send this type without asking first, and nobody answers it.
        if self.headers.get_content_type() != "audio/wav":
            message = "Send a WAV recording as audio/wav"
            self._fail(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "type", message)
            return
        code = parse_qs(address.query).get("language", [""])[0]
        language = next((x for x in self._languages if x.value == code), None)
        if language is None:
            self._fail(HTTPStatus.BAD_REQUEST, "language", "This language is not available")
            return
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            message = "The length of the recording is missing"
            self._fail(HTTPStatus.LENGTH_REQUIRED, "length", message)
            return
        if int(length) > self.server.limits.max_bytes:
            message = "The recording is too large"
            self._fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large", message)
            return
        if not self.server.places.acquire(blocking=False):
            message = "The server is busy. Please try again."
            self._fail(HTTPStatus.SERVICE_UNAVAILABLE, "busy", message)
            return
        try:
            self._transcribe(self.rfile.read(int(length)), language)
        finally:
            self.server.places.release()

    @property
    def _languages(self) -> tuple[Language, ...]:
        return self.server.languages

    def _transcribe(self, recording: bytes, language: Language) -> None:
        try:
            result = self.server.pipeline.transcribe(recording, language)
        except AudioError as error:
            self._fail(HTTPStatus.BAD_REQUEST, "unusable", str(error))
        except Exception as error:
            # The message of an unknown error could contain what was said.
            self.log_error("transcription failed: %s", type(error).__name__)
            message = "The transcription failed"
            self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, "failed", message)
        else:
            self._send_json(HTTPStatus.OK, describe(result, self.server.models.get(language)))

    def _fail(self, status: HTTPStatus, code: str, message: str) -> None:
        """The page translates the code. The message is for other programs."""
        self._send_json(status, {"error": message, "code": code})

    def _send_json(self, status: HTTPStatus, value: object) -> None:
        body = json.dumps(value, ensure_ascii=False).encode()
        self._send(status, body, "application/json; charset=utf-8")

    def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
        self.send_response(status)
        for name, value in _HEADERS.items():
            self.send_header(name, value)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Requests are not logged: who spoke, when and in which language is personal data."""
