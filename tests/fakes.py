"""Test doubles shared by several test modules."""

from __future__ import annotations

import fnmatch
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech import cli
from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.engines import (
    CTRANSLATE2,
    ENGINE_FILES,
    TRANSCRIBE_CPP,
    CTranslate2Transcriber,
    TranscribeCppTranscriber,
)
from polyglotspeech.asr.whisper import (
    BASELINE_MODEL,
    DecodingConfig,
    ModelSpec,
    Transcriber,
    WhisperTranscriber,
)
from polyglotspeech.languages import Language


class ScriptedTranscriber:
    """Returns prepared hypotheses in order and records every batch it receives."""

    confidence: float | None = None

    def __init__(self, hypotheses: Iterable[str]) -> None:
        self._hypotheses = list(hypotheses)
        self.batches: list[tuple[int, Language]] = []

    @property
    def model(self) -> ModelSpec:
        return BASELINE_MODEL

    @property
    def decoding(self) -> DecodingConfig:
        return DecodingConfig()

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def precision(self) -> str:
        return "fp32"

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        self.batches.append((len(audios), language))
        batch, self._hypotheses = self._hypotheses[: len(audios)], self._hypotheses[len(audios) :]
        return batch

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        return [Hypothesis(text, self.confidence) for text in self.transcribe(audios, language)]


REPO = "owner/repo"


class FakeHub:
    """Stores uploaded folders under a local directory, like a model repository."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.commits: list[str] = []

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        repo_type: str | None = None,
    ) -> Any:
        assert repo_id == REPO
        assert repo_type == "model"
        shutil.copytree(folder_path, self.root / (path_in_repo or ""), dirs_exist_ok=True)
        self.commits.append(commit_message or "")

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]:
        assert repo_id == REPO
        return sorted(
            p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()
        )

    def snapshot_download(
        self,
        repo_id: str,
        *,
        repo_type: str | None = None,
        local_dir: str | Path | None = None,
        allow_patterns: list[str] | str | None = None,
    ) -> Any:
        assert local_dir is not None
        assert isinstance(allow_patterns, list)
        for name in self.list_repo_files(repo_id):
            if any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                target = Path(local_dir) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(self.root / name, target)
        return str(local_dir)


def recorded_settings(engine: str, name: str) -> dict[str, Any]:
    """What a real evaluation records for a model in an engine, without loading any weights."""
    original = cli.MODELS[name]
    transcriber: Transcriber
    if engine == CTRANSLATE2:
        files = ENGINE_FILES[engine][original]
        transcriber = CTranslate2Transcriber(None, None, files.spec, "cuda", "fp16")
    elif engine == TRANSCRIBE_CPP:
        files = ENGINE_FILES[engine][original]
        transcriber = TranscribeCppTranscriber(None, {}, (), files.spec, "cuda", "fp16")
    elif original in COHERE_MODELS.values():
        transcriber = CohereTranscriber(None, None, original, "cuda")
    else:
        transcriber = WhisperTranscriber(None, None, original, "cuda")
    return {
        "model": asdict(transcriber.model),
        "decoding": asdict(transcriber.decoding),
        "precision": "fp16",
        "engine": engine,
    }
