from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from polyglotspeech.eval.language_check import check_language, passes
from polyglotspeech.languages import Language

PL, EN, TR = Language.POLISH, Language.ENGLISH, Language.TURKISH


def test_both_mistakes_are_counted() -> None:
    answers = iter([{PL: 0.8, EN: 0.1, TR: 0.1}] * 3 + [{PL: 0.3, EN: 0.6, TR: 0.1}])

    def detect(audios: Sequence[Any]) -> list[dict[Language, float]]:
        assert len(audios) == 1  # as in use
        return [next(answers)]

    report = check_language(detect, [np.zeros(16_000, dtype=np.float32)] * 4, PL)

    assert report["false_alarms"] == 0.25
    # The recording that sounds English would go unnoticed if English were selected.
    assert report["noticed"] == {"en": 0.75, "tr": 1.0}
    assert report["outputs"][3] == {"audio_seconds": 1.0, "pl": 0.3, "en": 0.6, "tr": 0.1}
    with pytest.raises(ValueError, match="No recordings"):
        check_language(detect, [], PL)


def test_the_limits_are_wider_for_difficult_recordings() -> None:
    def report(false_alarms: float, noticed: float = 0.99) -> dict[str, Any]:
        return {"false_alarms": false_alarms, "noticed": {"en": noticed, "tr": 1.0}}

    assert passes([report(0.02)], [report(0.05)])
    assert not passes([report(0.03)], [report(0.05)])
    assert not passes([report(0.02)], [report(0.06)])
    assert not passes([report(0.02)], [report(0.05, noticed=0.94)])
