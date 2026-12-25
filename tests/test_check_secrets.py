"""The secret scan guards every push, so its blind spots are tested in a throwaway repository."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check-secrets.sh"
# Put together here, so that the scan does not report this file.
TOKEN = "hf_" + "a" * 34
NOREPLY = "someone@users.noreply.github.com"


class Repository:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "--quiet", "--initial-branch=main")
        self.commit("base")
        self.git("tag", "base")

    def git(self, *arguments: str, email: str = NOREPLY) -> None:
        identity = {f"GIT_{role}_NAME": "Someone" for role in ("AUTHOR", "COMMITTER")}
        identity |= {f"GIT_{role}_EMAIL": email for role in ("AUTHOR", "COMMITTER")}
        subprocess.run(  # noqa: S603
            ["git", *arguments],  # noqa: S607
            cwd=self.root,
            env=os.environ | identity,
            check=True,
        )

    def commit(self, message: str, email: str = NOREPLY) -> None:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "--message", message, email=email)

    def scan(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            ["bash", str(SCRIPT), "base"],  # noqa: S607
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    return Repository(tmp_path)


def test_a_clean_history_passes(repository: Repository) -> None:
    (repository.root / "a.txt").write_text("nothing to see", encoding="utf-8")
    repository.commit("docs: add a file\n\n- first point")
    result = repository.scan()
    assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize("message", [f"add {TOKEN}", f"docs: notes\n\n- used {TOKEN}"])
def test_a_token_in_a_commit_message_is_found(repository: Repository, message: str) -> None:
    repository.commit(message)
    assert repository.scan().returncode == 1


def test_a_token_that_was_removed_again_is_found_but_not_printed(repository: Repository) -> None:
    file = repository.root / "settings.txt"
    file.write_text(f"token={TOKEN}", encoding="utf-8")
    repository.commit("add settings")
    file.unlink()
    repository.commit("remove settings")

    result = repository.scan()

    assert result.returncode == 1
    assert TOKEN not in result.stdout + result.stderr


def test_a_private_address_is_found(repository: Repository) -> None:
    repository.commit("fix: something", email="someone@example.org")
    assert repository.scan().returncode == 1


@pytest.mark.parametrize("name", ["voice.WAV", "folder/session.json"])
def test_a_recording_is_found(repository: Repository, name: str) -> None:
    file = repository.root / name
    file.parent.mkdir(exist_ok=True)
    file.write_text("{}", encoding="utf-8")
    repository.commit("feat: add a file")
    assert repository.scan().returncode == 1
