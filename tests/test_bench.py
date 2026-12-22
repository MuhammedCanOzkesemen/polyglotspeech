from __future__ import annotations

import numpy as np
import pytest

from polyglotspeech.eval.bench import measure_speed
from polyglotspeech.languages import Language
from tests.fakes import ScriptedTranscriber

PL = Language.POLISH


def _audio(seconds: float) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    return np.zeros(round(seconds * 16_000), dtype=np.float32)


def test_speed_excludes_the_warm_up_and_uses_every_repeat() -> None:
    transcriber = ScriptedTranscriber([""] * 100)
    # Two batches per repeat; each pair of readings is one timed batch.
    readings = iter([0.0, 1.0, 1.0, 2.0, 10.0, 12.0, 12.0, 14.0, 20.0, 23.0, 23.0, 26.0])

    result = measure_speed(
        transcriber,
        [_audio(4.0), _audio(4.0), _audio(2.0)],
        PL,
        batch_size=2,
        repeats=3,
        clock=lambda: next(readings),
    )

    assert transcriber.batches == [(2, PL)] + [(2, PL), (1, PL)] * 3
    assert result["audio_seconds"] == pytest.approx(10.0)
    assert result["real_time_factor_per_repeat"] == pytest.approx([0.2, 0.4, 0.6])
    assert result["real_time_factor"] == pytest.approx(0.4)
    assert result["batch_latency_seconds"]["p50"] == pytest.approx(2.0)
    assert result["batch_latency_seconds"]["max"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("count", "batch_size", "repeats"), [(0, 1, 1), (1, 0, 1), (1, 1, 0)], ids=str
)
def test_invalid_settings_are_rejected(count: int, batch_size: int, repeats: int) -> None:
    with pytest.raises(ValueError, match=r"No audio|positive"):
        measure_speed(ScriptedTranscriber([]), [_audio(1.0)] * count, PL, batch_size, repeats)
