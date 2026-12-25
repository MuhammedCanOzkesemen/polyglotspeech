"""One entrance for several models: the language decides which one transcribes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from threading import Lock

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.whisper import Recognizer
from polyglotspeech.languages import Language, get_spec


class LanguageRouter:
    """Sends audio to the model of its language.

    All models share one GPU, so only one of them works at a time and other callers wait. This
    also keeps engines apart that do not allow parallel calls.
    """

    def __init__(self, recognizers: Mapping[Language, Recognizer]) -> None:
        self._recognizers = dict(recognizers)
        self._lock = Lock()

    def recognize(
        self, audios: Sequence[npt.NDArray[np.float32]], language: Language
    ) -> list[Hypothesis]:
        """Transcribe a batch in the given language.

        Raises:
            ValueError: If no model is responsible for the language.
        """
        if language not in self._recognizers:
            raise ValueError(f"No model for {get_spec(language).display_name}")
        with self._lock:
            return self._recognizers[language].recognize(audios, language)
