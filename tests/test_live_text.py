"""Text while somebody still speaks: optional, only with a GPU, and never in the way."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from http.client import HTTPConnection
from threading import Event, Thread
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.router import LanguageRouter
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import (
    DETECTION_SETTINGS,
    AudioError,
    DetectionMode,
    LiveText,
    Segment,
    SileroDetector,
    SpeechPipeline,
    SpeechSettings,
)
from polyglotspeech.web.server import TranscriptionServer
from tests.conftest import encode_wav
from tests.fakes import ScriptedTranscriber

ROUTE = ["serve", "--route", "pl=cohere-transcribe-2", "--port", "0"]


class _Detector:
    settings = SpeechSettings()

    def __init__(self, *speech: Segment) -> None:
        self.speech = speech

    def detect(self, audio: npt.NDArray[np.float32]) -> list[Segment]:
        return list(self.speech)


class _Slow(ScriptedTranscriber):
    """Its first call works until ``go_on`` is set."""

    def __init__(self, hypotheses: Sequence[str]) -> None:
        super().__init__(hypotheses)
        self.started, self.go_on = Event(), Event()

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        self.started.set()
        assert self.go_on.wait(5)
        return super().recognize(audios, language)


SPEECH = Segment(0, 32_000)


def _ask(server: TranscriptionServer, path: str, body: bytes) -> tuple[int, Any]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("POST", path, body, {"Content-Type": "audio/wav"})
    response = connection.getresponse()
    answer = response.status, json.loads(response.read())
    connection.close()
    return answer


@pytest.fixture
def model() -> _Slow:
    model = _Slow(["Dzień", "Dzień dobry."])
    model.go_on.set()
    return model


@pytest.fixture
def server(model: _Slow) -> Iterator[TranscriptionServer]:
    languages = [Language.ENGLISH, Language.POLISH]
    router = LanguageRouter(dict.fromkeys(languages, model))
    pipeline, live = SpeechPipeline(router, _Detector(SPEECH)), LiveText(router, _Detector(SPEECH))
    with TranscriptionServer(("127.0.0.1", 0), pipeline, languages, live_text=live) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def test_the_model_hears_everything_so_far_and_only_speech() -> None:
    model = ScriptedTranscriber(["Dzień"])
    recording = encode_wav(3.0)
    assert LiveText(model, _Detector()).read(recording, Language.POLISH) == ""
    assert model.batches == []
    assert LiveText(model, _Detector(SPEECH)).read(recording, Language.POLISH) == "Dzień"
    with pytest.raises(AudioError):  # longer than anything that was measured
        LiveText(model, _Detector(SPEECH)).read(encode_wav(32.0), Language.POLISH)


def test_only_the_confirmed_language_has_live_text(server: TranscriptionServer) -> None:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request("GET", "/api/settings")
    settings = json.loads(connection.getresponse().read())
    connection.close()
    assert settings["languages"] == ["en", "pl"]
    assert settings["live"] == {"languages": ["pl"], "every_seconds": 2.0, "until_seconds": 30.0}
    assert _ask(server, "/api/live?language=pl", encode_wav(2.0)) == (200, {"text": "Dzień"})
    status, answer = _ask(server, "/api/live?language=en", encode_wav(2.0))
    assert (status, answer["code"]) == (400, "language")


def test_without_the_option_there_is_no_live_text(model: _Slow) -> None:
    pipeline = SpeechPipeline(model, _Detector(SPEECH))
    with TranscriptionServer(("127.0.0.1", 0), pipeline, [Language.POLISH]) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        assert _ask(server, "/api/live?language=pl", encode_wav(2.0))[0] == 404
        server.shutdown()
    assert model.batches == []


def test_the_final_text_waits_for_one_attempt_at_most(
    server: TranscriptionServer, model: _Slow
) -> None:
    answers: dict[str, tuple[int, Any]] = {}

    def ask(path: str) -> Thread:
        def run() -> None:
            answers[path] = _ask(server, f"/api/{path}?language=pl", encode_wav(2.0))

        thread = Thread(target=run)
        thread.start()
        return thread

    model.go_on.clear()
    live = ask("live")
    assert model.started.wait(5)
    second = _ask(server, "/api/live?language=pl", encode_wav(2.0))
    assert (second[0], second[1]["code"]) == (503, "busy")  # one attempt at a time
    final = ask("transcribe")
    model.go_on.set()
    live.join(5)
    final.join(5)
    assert answers["live"] == (200, {"text": "Dzień"})
    assert answers["transcribe"][1]["text"] == "Dzień dobry."
    assert not server.finals


def test_a_final_text_goes_first(server: TranscriptionServer, model: _Slow) -> None:
    server.finals.add(0)
    assert _ask(server, "/api/live?language=pl", encode_wav(2.0))[0] == 503
    assert model.batches == []
    server.finals.clear()
    assert _ask(server, "/api/live?language=pl", encode_wav(2.0))[0] == 200


def test_a_failed_attempt_says_nothing_about_the_words(
    server: TranscriptionServer, capsys: pytest.CaptureFixture[str]
) -> None:
    class Broken(LiveText):
        def read(self, recording: bytes, language: Language) -> str:
            raise RuntimeError("what the user said")

    assert _ask(server, "/api/live?language=pl", b"no audio")[1]["code"] == "unusable"
    server.live_text = Broken(ScriptedTranscriber([]), _Detector())
    status, answer = _ask(server, "/api/live?language=pl", encode_wav(2.0))
    assert (status, answer["code"]) == (500, "failed")
    log = capsys.readouterr().err
    assert "RuntimeError" in log
    assert "said" not in log
    assert not server.live_turn.locked()


def test_the_command_needs_a_gpu_and_the_measured_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    served: list[TranscriptionServer] = []
    loaded: list[str] = []
    detectors: list[SpeechSettings] = []

    def interrupt(server: TranscriptionServer) -> None:
        served.append(server)
        raise KeyboardInterrupt

    def load_model(device: str | None, *_: object) -> ScriptedTranscriber:
        loaded.append(str(device))
        return ScriptedTranscriber([])

    def load_detector(settings: SpeechSettings) -> _Detector:
        detectors.append(settings)
        return _Detector()

    monkeypatch.setattr(cli, "_load_transcriber", load_model)
    monkeypatch.setattr(SileroDetector, "load", load_detector)
    monkeypatch.setattr(TranscriptionServer, "serve_forever", interrupt)

    monkeypatch.setattr(cli, "default_device", lambda: "cpu")
    assert cli.main([*ROUTE, "--live", "pl"]) == cli.EXIT_USAGE_ERROR
    assert "needs a GPU" in capsys.readouterr().err
    for route in (["--route", "pl=large-v3"], ["--route", "en=cohere-transcribe-2"]):
        argv = ["serve", *route, "--port", "0", "--device", "cuda", "--live", "pl"]
        assert cli.main(argv) == cli.EXIT_USAGE_ERROR
        assert "pl=cohere-transcribe-2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([*ROUTE, "--live", "en"])
    assert loaded == []  # it says so before some minutes of loading

    assert cli.main(ROUTE) == cli.EXIT_OK
    assert served[-1].live_text is None
    assert len(detectors) == 1
    monkeypatch.setattr(cli, "default_device", lambda: "cuda")
    assert cli.main([*ROUTE, "--live", "pl"]) == cli.EXIT_OK
    assert served[-1].live_languages == [Language.POLISH]
    assert detectors[1:] == [
        DETECTION_SETTINGS[DetectionMode.ANSWERS],  # the final text is made as before
        DETECTION_SETTINGS[DetectionMode.GATE],
    ]
