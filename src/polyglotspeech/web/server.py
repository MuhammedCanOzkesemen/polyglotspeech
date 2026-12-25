"""A small web server for one team: it serves the page and transcribes recordings.

It uses only the standard library. A recording stays in memory until its answer is sent. Neither
audio nor text is written to a file or a log, and no address of a visitor. There is no login, so it
listens on this computer unless told otherwise; anything public needs a proxy with TLS and access
control in front of it.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from threading import BoundedSemaphore, Lock
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

from polyglotspeech.entities import ACCEPTED_LANGUAGES, SHOWN_KINDS, EntityTagger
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
MAX_CONNECTIONS = 64  # every one is a thread
READ_SECONDS = 120.0  # for a whole recording: a minute of sound needs 0.4 Mbit/s
MAX_TEXT_BYTES = 20_000  # a minute of fast speech has about 1,500 characters
_BLOCK = 64 * 1024
# Another website can let its own name point to this computer, and then ask with that name.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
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
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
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
        hosts: Iterable[str] = (),
        tagger: EntityTagger | None = None,
        tagged: Iterable[Language] = (),
    ) -> None:
        """Prepare the server; ``serve_forever`` starts it.

        Args:
            address: Where it listens.
            pipeline: Transcribes the recordings.
            languages: The languages that the pipeline has a model for.
            limits: The largest recording.
            models: Names for the page, which tells how a text was made.
            hosts: Names under which the page may be opened, besides those of this computer.
            tagger: Finds names and dates in a text that the user has read, on request.
            tagged: The languages for which it is offered.
        """
        folder = resources.files("polyglotspeech.web")
        self.pages = {
            path: (folder.joinpath(name).read_bytes(), kind)
            for path, (name, kind) in _FILES.items()
        }
        self.pipeline = pipeline
        self.languages = tuple(languages)
        self.limits = limits
        self.models = dict(models or {})
        self.hosts = LOCAL_HOSTS | {host.lower() for host in hosts}
        self.tagger = tagger
        self.tagged: frozenset[Language] = frozenset(tagged) if tagger else frozenset()
        self.tagging = Lock()
        self.places = BoundedSemaphore(MAX_WAITING)
        self.connections = BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(address, _Handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """The base class would log a traceback with the address of the visitor."""
        error = sys.exception()
        if not isinstance(error, ConnectionError | TimeoutError):  # the visitor went away
            print(f"A request failed: {type(error).__name__}", file=sys.stderr)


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
        if not self._is_for_this_server():
            return
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
        elif path == "/api/settings":
            settings = {
                "languages": [language.value for language in self._languages],
                "max_seconds": self.server.limits.max_seconds - SPARE_SECONDS,
                "entities": [x.value for x in self._languages if x in self.server.tagged],
            }
            self._send_json(HTTPStatus.OK, settings)
        elif path in self.server.pages:
            self._send(HTTPStatus.OK, *self.server.pages[path])
        else:
            self._fail(HTTPStatus.NOT_FOUND, "not_found", "There is no such page")

    def do_POST(self) -> None:
        if not self._is_for_this_server():
            return
        address = urlsplit(self.path)
        # Another website cannot send these types without asking first, and nobody answers it.
        if address.path == "/api/transcribe":
            kind, most, offered = "audio/wav", self.server.limits.max_bytes, self._languages
        elif address.path == "/api/entities" and self.server.tagged:
            kind, most, offered = "application/json", MAX_TEXT_BYTES, tuple(self.server.tagged)
        else:
            self._fail(HTTPStatus.NOT_FOUND, "not_found", "There is no such page")
            return
        if self.headers.get_content_type() != kind:
            self._fail(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "type", f"Send {kind}")
            return
        code = parse_qs(address.query).get("language", [""])[0]
        language = next((x for x in offered if x.value == code), None)
        if language is None:
            self._fail(HTTPStatus.BAD_REQUEST, "language", "This language is not available")
            return
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            message = "The length of the content is missing"
            self._fail(HTTPStatus.LENGTH_REQUIRED, "length", message)
            return
        if int(length) > most:
            message = "The content is too large"
            self._fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large", message)
            return
        if not self.server.places.acquire(blocking=False):
            # A browser that is still sending would not read the answer.
            for _ in self._body(int(length)):
                pass
            message = "The server is busy. Please try again."
            self._fail(HTTPStatus.SERVICE_UNAVAILABLE, "busy", message)
            return
        try:
            content = b"".join(self._body(int(length)))
            if kind == "audio/wav":
                self._transcribe(content, language)
            else:
                self._tag(content, language)
        finally:
            self.server.places.release()

    @property
    def _languages(self) -> tuple[Language, ...]:
        return self.server.languages

    def _is_for_this_server(self) -> bool:
        try:
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        except ValueError:
            host = None
        if host in self.server.hosts:
            return True
        message = "The page has another address; see --allow-host"
        self._fail(HTTPStatus.MISDIRECTED_REQUEST, "host", message)
        return False

    def _body(self, length: int) -> Iterator[bytes]:
        """The content of the request, for as long as somebody sends it in time.

        Raises:
            ConnectionError: If the browser stops sending.
            TimeoutError: If it needs too long.
        """
        end = time.monotonic() + READ_SECONDS
        while length:
            block = self.rfile.read1(min(length, _BLOCK))
            if not block:
                raise ConnectionError
            if time.monotonic() > end:
                raise TimeoutError
            length -= len(block)
            yield block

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

    def _tag(self, content: bytes, language: Language) -> None:
        """Whatever happens here, the text of the user is already on the page."""
        try:
            text = json.loads(content)["text"]
            if not isinstance(text, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            self._fail(HTTPStatus.BAD_REQUEST, "unusable", "Send a JSON object with a text")
            return
        tagger = self.server.tagger
        try:
            with self.server.tagging:
                found = tagger.find(text, language) if tagger else []
        except Exception as error:
            self.log_error("tagging failed: %s", type(error).__name__)
            self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, "failed", "The names were not found")
            return
        entities = [{"kind": x.kind.value, "text": x.text} for x in found if x.kind in SHOWN_KINDS]
        accepted = language in ACCEPTED_LANGUAGES
        self._send_json(HTTPStatus.OK, {"entities": entities, "experimental": not accepted})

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

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """For requests that the base class cannot read. It would repeat them in answer and log."""
        self.close_connection = True
        self._fail(HTTPStatus(code), "request", HTTPStatus(code).phrase)

    def log_message(self, format: str, *args: Any) -> None:
        """Without the address of the visitor, which the base class adds."""
        print(format % args, file=sys.stderr)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Requests are not logged: who spoke, when and in which language is personal data."""
