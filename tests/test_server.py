from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from http.client import HTTPConnection
from threading import Thread
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import Segment, SileroDetector, SpeechPipeline, SpeechSettings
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
    with TranscriptionServer(("127.0.0.1", 0), pipeline, languages) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield _Client(server)
        server.shutdown()


def test_the_page_and_its_files_are_served_with_a_strict_policy(client: _Client) -> None:
    for path, part in (("/", "<main>"), ("/app.js", "getUserMedia"), ("/capture.js", "capture")):
        status, content, headers = client.ask("GET", path)
        assert status == 200
        assert part in content
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert headers["Cache-Control"] == "no-store"
    assert client.ask("GET", "/server.py")[0] == 404
    assert client.ask("GET", "/../server.py")[0] == 404


def test_the_page_offers_only_the_loaded_languages(client: _Client) -> None:
    _, languages, _ = client.ask("GET", "/api/languages")
    assert languages == [{"code": "pl", "name": "Polish"}, {"code": "tr", "name": "Turkish"}]


def test_a_recording_becomes_text(client: _Client, transcriber: ScriptedTranscriber) -> None:
    transcriber.confidence = 0.95
    status, answer, _ = client.ask("POST", "/api/transcribe?language=pl", encode_wav(3.0))
    assert status == 200
    assert answer.pop("processing_seconds") >= 0
    assert answer == {
        "text": "Dzień dobry, jak się masz?",
        "speech_found": True,
        "warnings": [],
        "uncertain": False,
        "audio_seconds": 3.0,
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
    ("path", "body", "headers", "status"),
    [
        ("/api/transcribe?language=en", encode_wav(1.0), WAV, 400),  # no model for it
        ("/api/transcribe", encode_wav(1.0), WAV, 400),
        ("/api/transcribe?language=pl", b"no audio", WAV, 400),
        ("/api/transcribe?language=pl", encode_wav(61.0), WAV, 400),
        ("/api/transcribe?language=pl", b"{}", {"Content-Type": "text/plain"}, 415),
        ("/api/transcribe?language=pl", None, WAV | {"Content-Length": "-1"}, 411),
        ("/api/transcribe?language=pl", None, WAV | {"Content-Length": "99999999"}, 413),
        ("/api/other", encode_wav(1.0), WAV, 404),
    ],
)
def test_unusable_requests_are_refused(
    client: _Client, path: str, body: bytes | None, headers: dict[str, str], status: int
) -> None:
    found, answer, _ = client.ask("POST", path, body, headers)
    assert found == status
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
    assert (status, answer) == (500, {"error": "The transcription failed"})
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

    precisions: list[str | None] = []

    def load(*options: Any) -> ScriptedTranscriber:
        precisions.append(options[3])
        return ScriptedTranscriber([])

    monkeypatch.setattr(cli, "_load_transcriber", load)
    monkeypatch.setattr(SileroDetector, "load", lambda settings: _Detector())
    monkeypatch.setattr(TranscriptionServer, "serve_forever", interrupt)

    gates: list[str] = []
    monkeypatch.setattr(cli, "load_small", lambda name: gates.append(name))

    argv = ["serve", "--route", "tr=large-v3@ctranslate2:int8", "--gate", "tr=seda-v0.2"]
    assert cli.main([*argv, "--port", "0"]) == cli.EXIT_OK
    assert gates == ["seda-v0.2"]
    assert precisions == ["int8"]
    assert served[0].languages == (Language.TURKISH,)
    assert served[0].server_address[0] == "127.0.0.1"
    assert "Ready: http://127.0.0.1:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        ["--route", "tr=large-v3@ctranslate2:fp16"],
        ["--route", "tr=large-v3@transcribe.cpp:int8"],
        ["--route", "tr=large-v3", "--gate", "pl=seda-v0.2"],
        ["--route", "tr=large-v3", "--gate", "tr=large-v3"],
    ],
)
def test_the_command_refuses_unknown_precisions_and_gates(options: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["serve", *options])


def test_a_choice_is_named_as_on_the_command_line() -> None:
    assert str(cli.Choice("large-v3", "ctranslate2", "int8")) == "large-v3@ctranslate2:int8"
