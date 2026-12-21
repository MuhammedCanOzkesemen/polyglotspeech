"""Test doubles shared by several test modules."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import BASELINE_MODEL, DecodingConfig, ModelSpec
from polyglotspeech.languages import Language


class ScriptedTranscriber:
    """Returns prepared hypotheses in order and records every batch it receives."""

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

    def transcribe(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[str]:
        self.batches.append((len(audios), language))
        batch, self._hypotheses = self._hypotheses[: len(audios)], self._hypotheses[len(audios) :]
        return batch
