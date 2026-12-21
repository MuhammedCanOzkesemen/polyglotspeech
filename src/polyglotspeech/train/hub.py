"""Persistent checkpoints in a private Hugging Face Hub model repository.

Every checkpoint the trainer saves (LoRA adapter, optimizer, scheduler, gradient scaler, RNG
states, trainer state) is uploaded to ``checkpoints/checkpoint-<step>/`` before training
continues. A new session downloads the latest checkpoint and resumes from it.

transformers stores the *absolute path* of the best checkpoint in ``trainer_state.json`` and
silently forgets it on resume if that directory does not exist (``Trainer._inner_training_loop``
in transformers 5.27). The best checkpoint is therefore downloaded too and the recorded path
is rewritten to the new local directory, so early stopping and best-model selection survive a
change of machine.

The token comes from the ``HF_TOKEN`` environment variable (on Kaggle a Secret); it is never
logged or written to files.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

CHECKPOINTS_PREFIX = "checkpoints"
TRAINER_STATE_FILE = "trainer_state.json"
_CHECKPOINT_DIR = re.compile(r"checkpoint-(\d+)")


class HubApi(Protocol):
    """The subset of ``huggingface_hub.HfApi`` used here (a fake in tests)."""

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        repo_type: str | None = None,
    ) -> Any: ...

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]: ...

    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        local_dir: str | Path | None = None,
        allow_patterns: list[str] | str | None = None,
    ) -> Any: ...


def checkpoint_step(name: str) -> int | None:
    """The global step of a ``checkpoint-<step>`` directory name, or ``None``."""
    match = _CHECKPOINT_DIR.fullmatch(name)
    return int(match.group(1)) if match else None


def upload_checkpoint(api: HubApi, repo_id: str, checkpoint_dir: Path) -> None:
    """Upload one checkpoint directory. Fails loudly: a lost checkpoint is not acceptable."""
    if checkpoint_step(checkpoint_dir.name) is None:
        raise ValueError(f"{checkpoint_dir.name} is not a checkpoint directory")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(checkpoint_dir),
        path_in_repo=f"{CHECKPOINTS_PREFIX}/{checkpoint_dir.name}",
        commit_message=f"Add {checkpoint_dir.name}",
    )
    logger.info("Uploaded %s to %s", checkpoint_dir.name, repo_id)


def _remote_checkpoints(api: HubApi, repo_id: str) -> dict[int, str]:
    steps: dict[int, str] = {}
    for path in api.list_repo_files(repo_id, repo_type="model"):
        parts = path.split("/")
        # checkpoints/checkpoint-<step>/<file>
        if len(parts) >= 3 and parts[0] == CHECKPOINTS_PREFIX:
            step = checkpoint_step(parts[1])
            if step is not None:
                steps[step] = parts[1]
    return steps


def _download(api: HubApi, repo_id: str, name: str, output_dir: Path) -> Path:
    target = output_dir / name
    if target.exists():
        shutil.rmtree(target)
    staging = output_dir / f".download-{name}"
    if staging.exists():
        shutil.rmtree(staging)
    api.snapshot_download(
        repo_id,
        repo_type="model",
        allow_patterns=[f"{CHECKPOINTS_PREFIX}/{name}/*"],
        local_dir=str(staging),
    )
    downloaded = staging / CHECKPOINTS_PREFIX / name
    if not (downloaded / TRAINER_STATE_FILE).is_file():
        raise FileNotFoundError(f"{name} in {repo_id} has no {TRAINER_STATE_FILE}")
    shutil.move(downloaded, target)
    shutil.rmtree(staging)
    return target


def download_for_resume(api: HubApi, repo_id: str, output_dir: Path) -> Path | None:
    """Download the latest checkpoint (and the best one) for ``Trainer.train(resume_...)``.

    Returns:
        The local path of the latest checkpoint, or ``None`` if the repository has none.
    """
    remote = _remote_checkpoints(api, repo_id)
    if not remote:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    latest = _download(api, repo_id, remote[max(remote)], output_dir)

    state_path = latest / TRAINER_STATE_FILE
    state = json.loads(state_path.read_text(encoding="utf-8"))
    best_recorded = state.get("best_model_checkpoint")
    if best_recorded:
        best_name = Path(best_recorded).name
        best_step = checkpoint_step(best_name)
        if best_step is None or best_step not in remote:
            raise FileNotFoundError(f"Best checkpoint {best_name} is not in {repo_id}")
        best_local = latest if best_name == latest.name else None
        if best_local is None:
            best_local = _download(api, repo_id, best_name, output_dir)
        state["best_model_checkpoint"] = str(best_local)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    logger.info("Resuming from %s (best: %s)", latest.name, best_recorded)
    return latest
