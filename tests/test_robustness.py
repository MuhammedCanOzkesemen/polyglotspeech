from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest

from polyglotspeech.data.fleurs import FleursSample
from polyglotspeech.eval import robustness
from polyglotspeech.eval.robustness import (
    SILENCE,
    add_babble,
    non_speech_clips,
    transcribe_non_speech,
)
from polyglotspeech.languages import Language
from tests.fakes import ScriptedTranscriber

PL = Language.POLISH


def _samples(count: int = 10, scale: float = 0.1) -> list[FleursSample]:
    rng = np.random.default_rng(0)
    return [
        FleursSample(
            sample_id=100 + i,
            row_index=i,
            language=PL,
            audio=(scale * rng.standard_normal(8_000 + 500 * i)).astype(np.float32),
            sample_rate=16_000,
            transcription="a",
            raw_transcription="A",
        )
        for i in range(count)
    ]


def _power(audio: np.ndarray[Any, Any]) -> float:
    return float(np.mean(np.square(audio, dtype=np.float64)))


@pytest.mark.parametrize("snr_db", [10.0, 0.0])
def test_babble_has_the_requested_level_and_keeps_everything_else(snr_db: float) -> None:
    samples = _samples()
    for clean, noisy in zip(samples, add_babble(samples, snr_db), strict=True):
        noise = noisy.audio.astype(np.float64) - clean.audio
        assert 10 * np.log10(_power(clean.audio) / _power(noise)) == pytest.approx(snr_db, abs=0.01)
        assert noisy.audio.dtype == np.float32
        for field in fields(FleursSample):
            if field.name != "audio":
                assert getattr(noisy, field.name) == getattr(clean, field.name)


def test_babble_is_reproducible() -> None:
    first, second = (list(add_babble(_samples(), 5.0)) for _ in range(2))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.audio, b.audio)


def test_babble_does_not_clip() -> None:
    noisy = list(add_babble(_samples(scale=0.6), 0.0))
    assert max(float(np.abs(s.audio).max()) for s in noisy) == pytest.approx(1.0)


def test_babble_never_contains_the_same_sentence() -> None:
    # Rows 0 and 1 are recordings of one sentence. If row 1 were used as noise for row 0,
    # changing it would change the mixture.
    samples = _samples(8)
    samples[1] = replace(samples[1], sample_id=samples[0].sample_id)
    changed = [*samples]
    changed[1] = replace(samples[1], audio=np.ones(8_000, dtype=np.float32))
    ours, theirs = (next(iter(add_babble(s, 5.0))) for s in (samples, changed))
    np.testing.assert_array_equal(ours.audio, theirs.audio)


def test_babble_refuses_unusable_input() -> None:
    with pytest.raises(ValueError, match="at least 6 other sentences"):
        list(add_babble(_samples(6), 5.0))
    samples = _samples()
    samples[0] = replace(samples[0], audio=np.zeros(8_000, dtype=np.float32))
    with pytest.raises(ValueError, match="silent audio"):
        list(add_babble(samples, 5.0))


def test_non_speech_clips_have_the_stated_level_and_length() -> None:
    clips = non_speech_clips()
    assert len(clips) == 57
    for clip in clips:
        assert clip.audio.size == round(clip.seconds * 16_000)
        assert np.abs(clip.audio).max() < 1
        if clip.level_dbfs is None:
            assert clip.kind == SILENCE
            assert not clip.audio.any()
        else:
            assert 10 * np.log10(_power(clip.audio)) == pytest.approx(clip.level_dbfs, abs=0.01)
    for ours, theirs in zip(clips, non_speech_clips(), strict=True):
        np.testing.assert_array_equal(ours.audio, theirs.audio)


def test_pink_noise_falls_by_three_decibels_per_octave() -> None:
    noise = robustness._noise(robustness.PINK, 2**18, np.random.default_rng(1))
    power = np.abs(np.fft.rfft(noise)) ** 2
    low, high = power[1_000:2_000].mean(), power[2_000:4_000].mean()
    assert 10 * np.log10(low / high) == pytest.approx(3.0, abs=0.3)


def test_every_word_for_non_speech_counts_as_invented() -> None:
    transcriber = ScriptedTranscriber(["", " ... ", "Dziękuję za uwagę.", "la la la la", "!!!!!!"])
    result = transcribe_non_speech(transcriber, non_speech_clips()[:5], PL, batch_size=2)

    assert transcriber.batches == [(2, PL), (2, PL), (1, PL)]
    assert result["clips"] == 5
    assert result["clips_with_text"] == 2
    assert result["clips_with_loops"] == 2  # a repeated word, and a repeated symbol
    assert result["invented_words"] == 7
    assert result["outputs"][2]["text"] == "Dziękuję za uwagę."
    with pytest.raises(ValueError, match="No clips"):
        transcribe_non_speech(transcriber, [], PL)
