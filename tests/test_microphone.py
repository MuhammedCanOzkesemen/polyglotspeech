"""Our own recordings: the texts must stay apart from the numbers that may be published."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from polyglotspeech import cli
from polyglotspeech.data import FleursFormatError, load_session
from polyglotspeech.data.recordings import DEVICES, KINDS
from polyglotspeech.eval.microphone import compare_devices, numbers
from polyglotspeech.pipeline import Segment, SileroDetector, SpeechSettings
from tests.conftest import encode_wav
from tests.fakes import ScriptedTranscriber

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / "tools" / "recorder.html"


def _entry(
    name: str, kind: str, language: str | None, reference: str = "", device: str = "headset"
) -> dict[str, Any]:
    return {
        "id": name,
        "kind": kind,
        "device": device,
        "language": language,
        "reference": reference,
        "file": f"{name}.{device}.wav",
        "run": 1.5,
        "start": 0.25,
    }


@pytest.fixture
def recordings(tmp_path: Path) -> Path:
    folder = tmp_path / "recordings"
    folder.mkdir()
    entries = [
        _entry("pl-sentence-01", "sentence", "pl", "One two four."),
        _entry("pl-sentence-01", "sentence", "pl", "One two four.", device="laptop"),
        _entry("pl-sentence-01", "sentence", "pl", "One two four.", device="phone"),
        _entry("tr-short-01", "short", "tr", "Evet."),
        _entry("pl-free-01", "free", "pl"),
        _entry("room-01", "room", None),
    ]
    for entry in entries:
        (folder / entry["file"]).write_bytes(encode_wav(0.5))
    (folder / "session.json").write_text(json.dumps({"takes": entries}), encoding="utf-8")
    return folder


def _change(folder: Path, **values: Any) -> None:
    file = folder / "session.json"
    session = json.loads(file.read_text(encoding="utf-8"))
    session["takes"][0] |= values
    file.write_text(json.dumps(session), encoding="utf-8")


def test_reads_a_session_without_showing_its_texts(recordings: Path) -> None:
    takes = load_session(recordings)
    assert [take.language for take in takes] == ["pl", "pl", "pl", "tr", "pl", None]
    assert takes[0].reference == "One two four."
    assert "four" not in repr(takes)


@pytest.mark.parametrize(
    "change",
    [
        {"file": "missing.headset.wav"},
        {"file": "../outside.headset.wav"},
        {"kind": "song"},
        {"device": "radio"},
        {"language": "de"},
        {"reference": None, "id": None, "file": None},
    ],
    ids=["missing", "outside", "kind", "device", "language", "no file"],
)
def test_refuses_a_session_that_is_not_as_expected(
    recordings: Path, change: dict[str, Any]
) -> None:
    (recordings.parent / "outside.headset.wav").write_bytes(encode_wav(0.5))
    _change(recordings, **change)
    with pytest.raises(FleursFormatError):
        load_session(recordings)


def test_refuses_a_folder_without_recordings(tmp_path: Path) -> None:
    with pytest.raises(FleursFormatError, match="no readable"):
        load_session(tmp_path)
    (tmp_path / "session.json").write_text('{"takes": []}', encoding="utf-8")
    with pytest.raises(FleursFormatError, match="no recordings"):
        load_session(tmp_path)


class _AllSpeech:
    def __init__(self, settings: SpeechSettings) -> None:
        self.settings = settings

    def detect(self, audio: Any) -> list[Segment]:
        return [Segment(0, audio.size)]


def test_texts_and_numbers_are_written_to_different_files(
    recordings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transcriber = ScriptedTranscriber(["one two three"] * 20)
    transcriber.confidence = 0.5
    loaded = []

    def load(*arguments: object) -> ScriptedTranscriber:
        loaded.append(arguments)
        return transcriber

    monkeypatch.setattr(cli, "_load_transcriber", load)
    monkeypatch.setattr(SileroDetector, "load", _AllSpeech)
    output, texts = tmp_path / "numbers.json", tmp_path / "private" / "texts.jsonl"
    argv = ["microphone", "--route", "pl=large-v3", "--route", "en=medium"]
    argv += ["--recordings", str(recordings)]
    argv += ["--output", str(output), "--texts", str(texts)]

    assert cli.main(argv) == cli.EXIT_OK

    rows = [json.loads(line) for line in texts.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == 1  # nobody speaks English
    # Five recordings for Polish (the Turkish one has no model) in four modes.
    assert len(rows) == 20
    assert {row["mode"] for row in rows} == {"none", "trim", "leveled", "gate"}
    assert rows[0]["reference"] == "One two four."
    published = output.read_text(encoding="utf-8")
    shown = "".join(capsys.readouterr())
    for text in ("one two", "One two", "pl-sentence-01"):
        assert text not in published
        assert text not in shown
    results = json.loads(published)["results"]
    (pair,) = (p for p in json.loads(published)["same_moment"] if p["mode"] == "none")
    assert (pair["pairs"], pair["both_wrong"], pair["laptop_errors"]) == (1, 1, 1)
    (phone,) = (r for r in results if r["device"] == "phone" and r["mode"] == "gate")
    assert (phone["recordings"], phone["reference_words"], phone["substitutions"]) == (1, 3, 1)
    assert phone["wrong_recordings"] == 1
    assert phone["median_confidence"] == 0.5
    (free,) = (r for r in results if r["kind"] == "free" and r["mode"] == "none")
    assert (free["without_reference"], free["reference_words"]) == (1, 0)
    (room,) = (r for r in results if r["kind"] == "room" and r["mode"] == "none")
    assert room["with_text"] == 1

    assert cli.main(argv) == cli.EXIT_USAGE_ERROR  # never overwrites a result
    output.unlink()
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def test_needs_a_model_for_a_recorded_language(recordings: Path, tmp_path: Path) -> None:
    argv = ["microphone", "--route", "en=medium", "--recordings", str(recordings)]
    argv += ["--output", str(tmp_path / "n.json"), "--texts", str(tmp_path / "t.jsonl")]
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def _row(reference: str, text: str, kind: str = "short") -> dict[str, Any]:
    keys = {"id": "x", "kind": kind, "device": "laptop", "language": "en", "mode": "none"}
    return {**keys, "level_dbfs": -30.0, "reference": reference, "text": text, "confidence": None}


def test_counts_what_goes_wrong() -> None:
    rows = [_row("Yes.", ""), _row("Seven.", "7"), _row("Not now.", "now"), _row("Fine.", "Fine.")]
    (result,) = numbers(rows)
    assert result["wrong_recordings"] == 3
    assert (result["empty"], result["first_word_lost"]) == (1, 2)
    assert (result["reference_words"], result["deletions"]) == (5, 2)
    # "7" instead of "seven" is not counted here.
    assert (result["reference_words_no_digits"], result["errors_no_digits"]) == (4, 2)
    assert result["median_confidence"] is None


def test_compares_only_what_both_microphones_heard() -> None:
    def pair(name: str, headset: str, laptop: str, later: float = 0.0) -> list[dict[str, Any]]:
        first = _row("Not now.", headset) | {"id": name, "device": "headset", "moment": [1.0, 2.0]}
        second = first | {"device": "laptop", "text": laptop, "moment": [1.0, 2.0 + later]}
        return [first, second]

    rows = [
        *pair("a", "not now", "not now"),
        *pair("b", "not now", "now"),
        *pair("c", "now", "not now"),
        *pair("d", "now", ""),
        *pair("e", "now", "", later=5.0),  # recorded again with one microphone only
    ]
    (result,) = compare_devices(rows)
    assert result == {
        "language": "en",
        "kind": "short",
        "mode": "none",
        "pairs": 4,
        "both_right": 1,
        "only_headset_wrong": 1,
        "only_laptop_wrong": 1,
        "both_wrong": 1,
        "headset_errors": 2,
        "laptop_errors": 3,
    }


def test_the_recorder_cannot_send_anything_and_fits_the_reader() -> None:
    page = RECORDER.read_text(encoding="utf-8")
    assert "default-src 'none'" in page
    assert "connect-src" not in page
    assert not any(word in page for word in ("http://", "https://", "fetch(", "XMLHttpRequest"))
    for kind in KINDS:
        assert f'kind: "{kind}"' in page
    for device in DEVICES:
        assert f'"{device.removesuffix("-processed")}"' in page


def test_the_notebook_shows_only_numbers(
    recordings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    notebook = json.loads((ROOT / "notebooks" / "microphone_test.ipynb").read_text("utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    pinned = re.search(r'^COMMIT = "([0-9a-f]{40})"$', cells[0], re.MULTILINE)
    assert pinned is not None
    commit = pinned[1]

    def run(command: list[str], **options: object) -> SimpleNamespace:
        if command[1:3] == ["-m", "polyglotspeech"]:
            assert cli.main(command[3:]) == cli.EXIT_OK
        return SimpleNamespace(stdout=commit + "\n")

    monkeypatch.setattr(
        cli, "_load_transcriber", lambda *arguments: ScriptedTranscriber(["one two three"] * 50)
    )
    monkeypatch.setattr(SileroDetector, "load", _AllSpeech)
    monkeypatch.setattr("polyglotspeech.eval.run.installed_commit", lambda: commit)
    monkeypatch.setattr(subprocess, "run", run)
    folder = tmp_path / "kaggle"
    (folder / "input").mkdir(parents=True)
    recordings.rename(folder / "input" / "recordings")
    monkeypatch.chdir(folder)

    variables: dict[str, Any] = {}
    for number, source in enumerate(cells):
        exec(compile(source, f"cell {number}", "exec"), variables)  # noqa: S102 - our own code

    shown = capsys.readouterr().out
    assert "WER 33.3% (1 of 3 words)" in shown
    assert "1 pairs: 0 both right, 0 only headset wrong, 0 only laptop wrong, 1 both" in shown
    assert "one two" not in shown.lower()
    assert (folder / "private" / "texts.jsonl").is_file()
