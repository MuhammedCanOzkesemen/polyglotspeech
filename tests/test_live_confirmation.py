"""The confirmation of live text: one setting, new recordings, the limits of before."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest

from tests.test_live_notebook import ROOT, Player, _run

NOTEBOOK = "live_confirmation"


class PolishPlayer(Player):
    counts = {"pl": 480}  # noqa: RUF012


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("resource")  # Linux
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    module = pytest.importorskip("live_study")
    assert isinstance(module, ModuleType)
    return module


@pytest.mark.parametrize(("seconds", "missed"), [(0.1, []), (0.3, ["first_text"])])
def test_only_the_limits_decide(
    study: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    seconds: float,
    missed: list[str],
) -> None:
    result = _run(PolishPlayer(study, seconds=seconds), monkeypatch, tmp_path, NOTEBOOK)
    assert "FAILED" not in capsys.readouterr().out
    assert result["usable"], result["checks"]
    assert result["missed_limits"] == missed
    assert result["confirmed"] is (not missed)


def test_a_broken_run_decides_nothing(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _run(PolishPlayer(study, broken="pl-560"), monkeypatch, tmp_path, NOTEBOOK)
    assert not result["usable"]
    assert result["confirmed"] is None


def test_nobody_is_heard_more_than_twice(study: ModuleType) -> None:
    new = pytest.importorskip("new_recordings")
    rows = [("a", "raz")] * 50 + [("b", "dwa")] * 3 + [("None", "trzy"), (None, "x"), ("c", " ")]
    chosen = new.choose(rows)
    assert sorted(rows[number][0] for number in chosen) == ["a", "a", "b", "b"]
    assert {rows[number][0] for number in chosen[:2]} == {"a", "b"}
    assert chosen == new.choose(rows)


def test_the_first_study_shares_no_recording(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import numpy as np

    old = pytest.importorskip("streaming_study")
    new = pytest.importorskip("new_recordings")
    audio = np.zeros(1600, np.float32)

    def items(prefix: str, count: int, words: int) -> list[SimpleNamespace]:
        rest = " x" * (words - 1)
        return [
            SimpleNamespace(
                raw_transcription=f"{prefix}{n}{rest}", speaker_id="s", audio=audio, row_index=n
            )
            for n in range(count)
        ]

    files = {
        0: items("a", 90, 2) + items("b", 200, 6),
        1: items("c", 170, 2) + items("d", 200, 6),
    }
    for module in (old, new):
        monkeypatch.setattr(module, "download_commands", lambda parts=(0, 1): list(parts))
        monkeypatch.setattr(module, "iter_commands", lambda part: iter(files[part]))
        monkeypatch.setattr(module, "download_split", lambda *_: None)
        monkeypatch.setattr(module, "iter_samples", lambda *_: iter(items("f", 338, 9) * 2))
        monkeypatch.setattr(module, "download_mls_dev", lambda: None)
        monkeypatch.setattr(module, "iter_mls_samples", lambda _: iter(items("m", 512, 9)))
    from polyglotspeech.languages import Language

    first = {said for _, _, said, _ in old.recordings(Language.POLISH)}
    second = [*new.commands(), *new.sentences(), *new.books()]
    assert len(second) == 400
    assert not first & {said for _, _, said, _ in second}
