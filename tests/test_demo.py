"""The protection in front of the public demo. The demo itself runs in the workflow demo.yml."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest

from front import ASK, Front, describe_refusal
from polyglotspeech.web.server import PAGE_HEADERS, read_pages

ROOT = Path(__file__).resolve().parents[1]
GRADIO = "answered by Gradio"


async def _gradio(scope: Any, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": GRADIO.encode()})


def _ask(method: str, path: str, length: str | None = None) -> tuple[int, dict[str, str], str]:
    front = Front(_gradio, read_pages(), {"languages": ["pl"]}, PAGE_HEADERS, max_bytes=100)
    sent: list[MutableMapping[str, Any]] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    async def receive() -> MutableMapping[str, Any]:
        raise AssertionError("nothing is read before the request is allowed")

    headers = [] if length is None else [(b"content-length", length.encode())]
    scope = {"type": "http", "method": method, "path": path, "headers": headers}
    asyncio.run(front(scope, receive, send))
    start, body = sent
    answered = {name.decode(): value.decode() for name, value in start["headers"]}
    return start["status"], answered, body["body"].decode()


def test_the_page_comes_from_the_product_with_its_headers() -> None:
    status, headers, body = _ask("GET", "/")
    assert status == 200
    assert body.startswith("<!DOCTYPE html>")
    policy = headers["content-security-policy"]
    assert "script-src 'self'" in policy
    assert "frame-ancestors 'self' https://huggingface.co" in policy  # the page of the Space

    assert _ask("HEAD", "/")[2] == ""
    assert json.loads(_ask("GET", "/api/settings")[2]) == {"languages": ["pl"]}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/gradio_api/upload"),
        ("GET", "/gradio_api/file=/etc/passwd"),
        ("GET", "/gradio_api/runs"),
        ("POST", "/gradio_api/run/transcribe"),
        ("POST", "/gradio_api/call/transcribe"),
        ("GET", "/monitoring"),
        ("POST", "/"),
        ("GET", ASK),
    ],
)
def test_what_the_demo_does_not_need_is_closed(method: str, path: str) -> None:
    assert _ask(method, path)[0] == 404


def test_a_transcription_reaches_gradio() -> None:
    for method, path in (
        ("GET", "/config"),
        ("GET", "/gradio_api/queue/data"),
        ("GET", "/gradio_api/heartbeat/abc"),
    ):
        assert _ask(method, path)[2] == GRADIO
    assert _ask("POST", ASK, "100")[2] == GRADIO


@pytest.mark.parametrize("length", [None, "101", "-1", "many", "9" * 5000])
def test_a_question_without_a_length_or_too_large_is_refused(length: str | None) -> None:
    assert _ask("POST", ASK, length)[0] == 413


def test_only_pages_are_answered() -> None:
    reached = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope["type"])

    front = Front(app, {}, {}, PAGE_HEADERS, max_bytes=1)
    for kind in ("lifespan", "websocket"):
        asyncio.run(front({"type": kind}, None, None))  # type: ignore[arg-type]  # not used
    assert reached == ["lifespan"]


def test_the_demo_uses_the_pinned_models_of_the_product() -> None:
    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.whisper import WHISPER_MODELS

    readme = (ROOT / "demo/README.md").read_text("utf-8")
    lines = re.findall(r"^  - (\S+) \S+ ([0-9a-f]{40})$", readme, re.MULTILINE)
    used = (COHERE_MODELS["cohere-transcribe-2"], WHISPER_MODELS["bitig-large-v1"])
    assert lines == [(spec.repo_id, spec.revision) for spec in used]
    app = (ROOT / "demo/app.py").read_text("utf-8")
    assert "run_history=False" in app  # Gradio would keep recordings and texts in the browser


@pytest.mark.parametrize(
    ("message", "logged"),
    [
        (
            "You have exceeded your free ZeroGPU quota (30s requested vs. 12s left). Try again in "
            "3:20:11. 203.0.113.7 hf_secret",
            "30 s asked for, 12 s left",
        ),
        ("You have exceeded your ZeroGPU runs limit. 203.0.113.7", "too many runs"),
        ("203.0.113.7 hf_secret", "RuntimeError"),
    ],
)
def test_the_log_takes_only_numbers_from_a_refusal(message: str, logged: str) -> None:
    assert describe_refusal(RuntimeError(message)) == logged
