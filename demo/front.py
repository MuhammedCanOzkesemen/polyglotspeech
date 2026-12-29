"""What stands between the visitors of the public demo and Gradio.

Gradio brings many addresses that this demo does not need: uploading files to the disk, reading
files, a history of all runs. Only those that a transcription needs are open. The page itself is the
one of the product, with another ``connection.js``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Any

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
App = Callable[[Scope, Receive, Send], Awaitable[None]]

ASK = "/gradio_api/queue/join"
OPEN = {
    ("GET", "/config"),
    ("GET", "/gradio_api/info"),
    ("GET", "/gradio_api/queue/data"),
    ("GET", "/gradio_api/startup-events"),  # Gradio asks itself while it starts
    ("POST", "/gradio_api/cancel"),
    ("POST", ASK),
}
HEARTBEAT = "/gradio_api/heartbeat/"
# Hugging Face shows the demo in a frame of its own page.
FRAMES = "frame-ancestors 'self' https://huggingface.co"


def describe_refusal(error: Exception) -> str:
    """Why ZeroGPU gave no GPU, for the log. Only numbers are taken from the sentence of the
    library, so nothing about a visitor can get into the log with it."""
    if found := re.search(r"\((\d+)s requested vs\. (-?\d+)s left\)", str(error)):
        return f"{found[1]} s asked for, {found[2]} s left"
    return "too many runs" if "runs limit" in str(error) else type(error).__name__


class Front:
    """Serves the page and its settings, and lets only known requests through to Gradio."""

    def __init__(
        self,
        app: App,
        pages: Mapping[str, tuple[bytes, str]],
        settings: Mapping[str, Any],
        headers: Mapping[str, str],
        max_bytes: int,
    ) -> None:
        """Prepare the answers.

        Args:
            app: Gradio.
            pages: The files of the page, by their address, each with its type.
            settings: What the page has to know: languages, models and the longest recording.
            headers: The security headers of the product.
            max_bytes: The largest question to a model.
        """
        policy = headers["Content-Security-Policy"].replace("frame-ancestors 'none'", FRAMES)
        self._app = app
        self._headers = {**headers, "Content-Security-Policy": policy}
        self._answers = {
            **pages,
            "/api/settings": (json.dumps(settings).encode(), "application/json"),
            "/api/health": (b'{"status": "ok"}', "application/json"),
        }
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":
            return  # no web sockets
        method, path = scope["method"], scope["path"]
        if path in self._answers and method in {"GET", "HEAD"}:
            await self._answer(send, 200, *self._answers[path], with_body=method == "GET")
        elif (method, path) not in OPEN and not (method == "GET" and path.startswith(HEARTBEAT)):
            await self._answer(send, 404, b"There is no such page", "text/plain")
        elif path == ASK and not self._is_small(scope):
            await self._answer(send, 413, b'{"detail": "too large"}', "application/json")
        else:
            await self._app(scope, receive, send)

    def _is_small(self, scope: Scope) -> bool:
        length = dict(scope["headers"]).get(b"content-length", b"")
        return length.isdigit() and len(length) < 12 and int(length) <= self._max_bytes

    async def _answer(
        self, send: Send, status: int, body: bytes, kind: str, with_body: bool = True
    ) -> None:
        headers = {**self._headers, "Content-Type": kind, "Content-Length": str(len(body))}
        raw = [(name.lower().encode(), value.encode()) for name, value in headers.items()]
        await send({"type": "http.response.start", "status": status, "headers": raw})
        await send({"type": "http.response.body", "body": body if with_body else b""})
