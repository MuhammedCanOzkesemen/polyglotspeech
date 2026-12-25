from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    OutputWarning,
    Segment,
    SileroDetector,
    SoundCheck,
    SpeechPipeline,
    SpeechSettings,
)
from polyglotspeech.web import server
from polyglotspeech.web.server import MAX_WAITING, TranscriptionServer
from tests.conftest import encode_wav
from tests.fakes import ScriptedTranscriber

WAV = {"Content-Type": "audio/wav"}


class _Detector:
    settings = SpeechSettings(short_seconds=1.5)
    speech: tuple[Segment, ...] = (Segment(0, 32_000),)

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        return list(self.speech)


class _Broken(ScriptedTranscriber):
    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        raise RuntimeError("what the user said")


class _Client:
    def __init__(self, server: TranscriptionServer) -> None:
        self.server = server

    def ask(
        self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] = WAV
    ) -> tuple[int, Any, dict[str, str]]:
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        content, found = response.read(), dict(response.getheaders())
        connection.close()
        is_json = found["Content-Type"].startswith("application/json")
        return response.status, json.loads(content) if is_json else content.decode(), found


@pytest.fixture
def transcriber() -> ScriptedTranscriber:
    return ScriptedTranscriber(["Dzień dobry, jak się masz?"])


@pytest.fixture
def detector() -> _Detector:
    return _Detector()


@pytest.fixture
def client(transcriber: ScriptedTranscriber, detector: _Detector) -> Iterator[_Client]:
    pipeline = SpeechPipeline(transcriber, detector)
    languages = [Language.POLISH, Language.TURKISH]
    models = {Language.POLISH: "owner/model"}
    with TranscriptionServer(("127.0.0.1", 0), pipeline, languages, models=models) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield _Client(server)
        server.shutdown()


def test_the_page_and_its_files_are_served_with_a_strict_policy(client: _Client) -> None:
    for path, part in (("/", "<main id="), ("/app.js", "getUserMedia"), ("/texts.js", "TEXTS")):
        status, content, headers = client.ask("GET", path)
        assert status == 200
        assert part in content
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert headers["Cache-Control"] == "no-store"
    assert client.ask("GET", "/server.py")[0] == 404
    assert client.ask("GET", "/../server.py")[0] == 404


def test_the_page_offers_only_the_loaded_languages_and_stops_before_the_limit(
    client: _Client,
) -> None:
    _, settings, _ = client.ask("GET", "/api/settings")
    assert settings == {"languages": ["pl", "tr"], "max_seconds": 59.0}


def test_the_page_has_a_text_for_every_warning_and_error() -> None:
    folder = Path(server.__file__).parent
    texts = (folder / "texts.js").read_text("utf-8")
    code = Path(server.__file__).read_text("utf-8")
    codes = set(re.findall(r'_fail\(\s*HTTPStatus\.\w+, "(\w+)"', code))
    assert {"busy", "failed", "unusable", "too_large", "language"} < codes
    # A page of this server cannot cause the others; it has one sentence for them.
    shown = codes - {"not_found", "type", "length"} | {"other"}
    keys = [f"error_{code}" for code in shown] + [f"warning_{w.value}" for w in OutputWarning]
    keys += [f"speech_{language.value}" for language in Language]
    for key in keys:
        assert texts.count(f"{key}: ") == 3, f"{key} needs a text in three languages"


def test_a_recording_becomes_text(client: _Client, transcriber: ScriptedTranscriber) -> None:
    transcriber.confidence = 0.95
    status, answer, _ = client.ask("POST", "/api/transcribe?language=pl", encode_wav(3.0))
    assert status == 200
    stages = answer.pop("stage_seconds")
    assert list(stages) == ["read", "detect_speech", "transcribe", "check"]
    assert answer == {
        "text": "Dzień dobry, jak się masz?",
        "speech_found": True,
        "warnings": [],
        "uncertain": False,
        "model": "owner/model",
        "audio_seconds": 3.0,
        "speech_seconds": 2.0,
    }
    assert transcriber.batches == [(1, Language.POLISH)]


def test_an_uncertain_short_answer_is_marked(
    client: _Client, transcriber: ScriptedTranscriber, detector: _Detector
) -> None:
    transcriber.confidence = 0.7
    detector.speech = (Segment(16_000, 28_000),)
    _, answer, _ = client.ask("POST", "/api/transcribe?language=pl", encode_wav(3.0))
    assert answer["uncertain"]
    assert "short_speech" in answer["warnings"]


def test_silence_is_reported_and_not_transcribed(client: _Client, detector: _Detector) -> None:
    detector.speech = ()
    _, answer, _ = client.ask("POST", "/api/transcribe?language=tr", encode_wav(1.0))
    assert (answer["text"], answer["speech_found"]) == ("", False)


@pytest.mark.parametrize(
    ("path", "body", "headers", "status", "code"),
    [
        ("/api/transcribe?language=en", encode_wav(1.0), WAV, 400, "language"),  # no model for it
        ("/api/transcribe", encode_wav(1.0), WAV, 400, "language"),
        ("/api/transcribe?language=pl", b"no audio", WAV, 400, "unusable"),
        ("/api/transcribe?language=pl", encode_wav(61.0), WAV, 400, "unusable"),
        ("/api/transcribe?language=pl", b"{}", {"Content-Type": "text/plain"}, 415, "type"),
        ("/api/transcribe?language=pl", None, WAV | {"Content-Length": "-1"}, 411, "length"),
        (
            "/api/transcribe?language=pl",
            None,
            WAV | {"Content-Length": "99999999"},
            413,
            "too_large",
        ),
        ("/api/other", encode_wav(1.0), WAV, 404, "not_found"),
    ],
)
def test_unusable_requests_are_refused(
    client: _Client,
    path: str,
    body: bytes | None,
    headers: dict[str, str],
    status: int,
    code: str,
) -> None:
    found, answer, _ = client.ask("POST", path, body, headers)
    assert (found, answer["code"]) == (status, code)
    assert answer["error"]


def test_too_many_requests_are_refused(client: _Client) -> None:
    for _ in range(MAX_WAITING):
        client.server.places.acquire()
    path = "/api/transcribe?language=pl"
    assert client.ask("POST", path, encode_wav(1.0))[0] == 503
    client.server.places.release()
    assert client.ask("POST", path, encode_wav(1.0))[0] == 200


def test_nothing_that_was_said_reaches_the_log(
    client: _Client, detector: _Detector, capsys: pytest.CaptureFixture[str]
) -> None:
    path = "/api/transcribe?language=pl"
    client.ask("POST", path, encode_wav(2.0))
    assert capsys.readouterr().err == ""

    client.server.pipeline = SpeechPipeline(_Broken([]), detector)
    status, answer, _ = client.ask("POST", path, encode_wav(2.0))
    assert (status, answer) == (500, {"error": "The transcription failed", "code": "failed"})
    log = capsys.readouterr().err
    assert "RuntimeError" in log
    assert "said" not in log


def test_the_command_serves_the_models_of_the_route(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served: list[TranscriptionServer] = []

    def interrupt(server: TranscriptionServer) -> None:
        served.append(server)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_load_transcriber", lambda *_: ScriptedTranscriber([]))
    checked: list[tuple[Language, ...]] = []

    def load(settings: SpeechSettings) -> _Detector:
        checked.append(settings.confirm_languages)
        return _Detector()

    monkeypatch.setattr(SileroDetector, "load", load)
    monkeypatch.setattr(TranscriptionServer, "serve_forever", interrupt)

    checks: list[bool] = []
    monkeypatch.setattr(SoundCheck, "load", lambda: checks.append(True))

    assert cli.main(["serve", "--route", "tr=large-v3", "--port", "0"]) == cli.EXIT_OK
    assert checks == []
    routes = ["--route", "pl=large-v3", "--route", "en=large-v3"]
    argv = ["serve", *routes, "--sound-check", "en", "--port", "0"]
    assert cli.main(argv) == cli.EXIT_OK
    assert checks == [True]
    assert checked[-1] == (Language.ENGLISH,)  # Polish stays as it is
    with pytest.raises(SystemExit):
        cli.main(["serve", "--route", "tr=large-v3", "--sound-check", "tr"])
    assert served[0].languages == (Language.TURKISH,)
    assert served[0].server_address[0] == "127.0.0.1"
    assert "Ready: http://127.0.0.1:" in capsys.readouterr().out
