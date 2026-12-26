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
from threading import BoundedSemaphore, Lock, get_ident
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DEFAULT_LIMITS,
    AudioError,
    AudioLimits,
    LiveText,
    SpeechPipeline,
    Transcription,
)
from polyglotspeech.pipeline.live import (
    LIVE_EVERY_SECONDS,
    LIVE_LANGUAGES,
    LIVE_UNTIL_SECONDS,
)

# Texts under it are marked. Experiment C1 chose 0.89 to 0.95 per data set for clearly wrong texts.
# It does not find single wrong words: 293 of 297 such texts are above it. So the page never shows
# the number, and always asks the user to read the text.
UNCERTAIN_BELOW = 0.9
SPARE_SECONDS = 1.0  # the page stops this long before the limit, because its clock is not exact
MAX_WAITING = 4  # requests that may be read, or wait for a model, at the same time
MAX_CONNECTIONS = 64  # every one is a thread
READ_SECONDS = 120.0  # for a whole recording: a minute of sound needs 0.4 Mbit/s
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
        live_text: LiveText | None = None,
    ) -> None:
        """Prepare the server; ``serve_forever`` starts it.

        Args:
            address: Where it listens.
            pipeline: Transcribes the recordings.
            languages: The languages that the pipeline has a model for.
            limits: The largest recording.
            models: Names for the page, which tells how a text was made.
            hosts: Names under which the page may be opened, besides those of this computer.
            live_text: Shows text while somebody speaks; needs a GPU. Without it, nobody sees any.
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
        self.live_text = live_text
        self.live_languages = [x for x in LIVE_LANGUAGES if live_text and x in self.languages]
        self.live_turn = Lock()
        self.finals: set[int] = set()  # threads that work on a final text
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
                "live": self._live_settings(),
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
        is_live = address.path == "/api/live" and bool(self.server.live_languages)
        if address.path != "/api/transcribe" and not is_live:
            self._fail(HTTPStatus.NOT_FOUND, "not_found", "There is no such page")
            return
        # Another website cannot send this type without asking first, and nobody answers it.
        if self.headers.get_content_type() != "audio/wav":
            message = "Send a WAV recording as audio/wav"
            self._fail(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "type", message)
            return
        code = parse_qs(address.query).get("language", [""])[0]
        offered = self.server.live_languages if is_live else self._languages
        language = next((x for x in offered if x.value == code), None)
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
        if is_live:
            self._show_live_text(int(length), language)
            return
        if not self.server.places.acquire(blocking=False):
            self._refuse_as_busy(int(length))
            return
        self.server.finals.add(get_ident())
        try:
            self._transcribe(b"".join(self._body(int(length))), language)
        finally:
            self.server.finals.discard(get_ident())
            self.server.places.release()

    def _show_live_text(self, length: int, language: Language) -> None:
        """The text so far. It never waits: a final text and another live text go first."""
        server = self.server
        live_text = server.live_text
        if live_text is None or server.finals or not server.live_turn.acquire(blocking=False):
            self._refuse_as_busy(length)
            return
        try:
            recording = b"".join(self._body(length))
            if server.finals:  # one arrived in the meantime
                self._refuse_as_busy(0)
                return
            text = live_text.read(recording, language)
        except AudioError as error:
            self._fail(HTTPStatus.BAD_REQUEST, "unusable", str(error))
        except (ConnectionError, TimeoutError):
            raise
        except Exception as error:
            self.log_error("live text failed: %s", type(error).__name__)
            self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, "failed", "There is no live text")
        else:
            self._send_json(HTTPStatus.OK, {"text": text})
        finally:
            server.live_turn.release()

    def _live_settings(self) -> dict[str, Any] | None:
        if not self.server.live_languages:
            return None
        return {
            "languages": [language.value for language in self.server.live_languages],
            "every_seconds": LIVE_EVERY_SECONDS,
            "until_seconds": LIVE_UNTIL_SECONDS,
        }

    def _refuse_as_busy(self, unread: int) -> None:
        # A browser that is still sending would not read the answer.
        for _ in self._body(unread):
            pass
        message = "The server is busy. Please try again."
        self._fail(HTTPStatus.SERVICE_UNAVAILABLE, "busy", message)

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
