"""Tests for checkpoint persistence on the Hub, with an in-memory fake of HfApi."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglotspeech.train.hub import (
    TRAINER_STATE_FILE,
    checkpoint_step,
    download_for_resume,
    upload_checkpoint,
)
from tests.fakes import REPO, FakeHub


def _checkpoint(base: Path, step: int, best: str | None) -> Path:
    path = base / f"checkpoint-{step}"
    path.mkdir(parents=True)
    state = {"global_step": step, "best_model_checkpoint": best}
    (path / TRAINER_STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
    (path / "optimizer.pt").write_bytes(b"optimizer %d" % step)
    return path


@pytest.fixture
def hub(tmp_path: Path) -> FakeHub:
    root = tmp_path / "remote"
    root.mkdir()
    return FakeHub(root)


def test_checkpoint_step_parses_directory_names() -> None:
    assert checkpoint_step("checkpoint-150") == 150
    assert checkpoint_step("checkpoint-") is None
    assert checkpoint_step("adapter") is None


def test_upload_rejects_other_directories(hub: FakeHub, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a checkpoint"):
        upload_checkpoint(hub, REPO, tmp_path)


def test_empty_repository_means_a_fresh_start(hub: FakeHub, tmp_path: Path) -> None:
    (hub.root / "README.md").write_text("model card", encoding="utf-8")
    assert download_for_resume(hub, REPO, tmp_path / "run") is None


def test_resume_downloads_latest_and_best_and_rewrites_the_best_path(
    hub: FakeHub, tmp_path: Path
) -> None:
    old_run = tmp_path / "old-machine"
    for step, best in ((50, None), (100, "/kaggle/working/run/checkpoint-50"), (150, None)):
        recorded = best if step != 150 else "/kaggle/working/run/checkpoint-100"
        upload_checkpoint(hub, REPO, _checkpoint(old_run, step, recorded))
    assert hub.commits == ["Add checkpoint-50", "Add checkpoint-100", "Add checkpoint-150"]

    run = tmp_path / "new-machine"
    latest = download_for_resume(hub, REPO, run)

    assert latest == run / "checkpoint-150"
    assert (latest / "optimizer.pt").read_bytes() == b"optimizer 150"
    state = json.loads((latest / TRAINER_STATE_FILE).read_text(encoding="utf-8"))
    assert state["best_model_checkpoint"] == str(run / "checkpoint-100")
    assert (run / "checkpoint-100" / "optimizer.pt").read_bytes() == b"optimizer 100"
    assert not (run / "checkpoint-50").exists()
    assert sorted(p.name for p in run.iterdir()) == ["checkpoint-100", "checkpoint-150"]


def test_resume_when_the_latest_checkpoint_is_the_best(hub: FakeHub, tmp_path: Path) -> None:
    upload_checkpoint(hub, REPO, _checkpoint(tmp_path / "old", 20, "/elsewhere/checkpoint-20"))
    run = tmp_path / "run"
    (run / "checkpoint-20").mkdir(parents=True)  # stale local copy is replaced

    latest = download_for_resume(hub, REPO, run)

    assert latest is not None
    state = json.loads((latest / TRAINER_STATE_FILE).read_text(encoding="utf-8"))
    assert state["best_model_checkpoint"] == str(latest)
    assert (latest / "optimizer.pt").exists()


def test_resume_fails_if_the_best_checkpoint_is_missing(hub: FakeHub, tmp_path: Path) -> None:
    upload_checkpoint(hub, REPO, _checkpoint(tmp_path / "old", 40, "/x/checkpoint-20"))
    with pytest.raises(FileNotFoundError, match="checkpoint-20"):
        download_for_resume(hub, REPO, tmp_path / "run")


def test_resume_fails_on_an_incomplete_checkpoint(hub: FakeHub, tmp_path: Path) -> None:
    incomplete = tmp_path / "old" / "checkpoint-10"
    incomplete.mkdir(parents=True)
    (incomplete / "optimizer.pt").write_bytes(b"x")
    upload_checkpoint(hub, REPO, incomplete)
    with pytest.raises(FileNotFoundError, match=TRAINER_STATE_FILE):
        download_for_resume(hub, REPO, tmp_path / "run")
