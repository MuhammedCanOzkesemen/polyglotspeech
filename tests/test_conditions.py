from __future__ import annotations

import numpy as np
import pytest

from polyglotspeech import cli
from polyglotspeech.data import MediaSpeechSample
from polyglotspeech.data.acoustics import AcousticLibrary
from polyglotspeech.eval.conditions import CONDITIONS, add_room, degrade
from polyglotspeech.eval.robustness import Audio, recorded_clips, rms


def _speech(rows: int = 3) -> list[MediaSpeechSample]:
    rng = np.random.default_rng(1)
    return [
        MediaSpeechSample(i, (0.05 * rng.standard_normal(20_000)).astype(np.float32), "a")
        for i in range(rows)
    ]


def _in(name: str, library: AcousticLibrary, samples: list[MediaSpeechSample]) -> list[Audio]:
    return [sample.audio for sample in degrade(samples, CONDITIONS[name], library)]


@pytest.mark.parametrize("name", ["noise-10", "noise-5", "noise-0"])
def test_noise_has_the_requested_level(name: str, acoustics: AcousticLibrary) -> None:
    (sample,) = _speech(1)
    noise = _in(name, acoustics, [sample])[0] - sample.audio
    measured = 20 * np.log10(rms(sample.audio) / rms(noise))
    assert measured == pytest.approx(CONDITIONS[name].snr_db, abs=0.01)


def test_the_audio_depends_only_on_the_utterance(acoustics: AcousticLibrary) -> None:
    samples = _speech()
    for name in ("noise-5", "room", "room-noise-10", "waiting"):
        together, alone = _in(name, acoustics, samples), _in(name, acoustics, samples[2:])
        np.testing.assert_array_equal(together[2], alone[0])


def test_an_utterance_has_the_same_noise_at_every_level(acoustics: AcousticLibrary) -> None:
    (sample,) = _speech(1)
    quiet, loud = (
        _in(name, acoustics, [sample])[0] - sample.audio for name in ("noise-10", "noise-0")
    )
    assert np.corrcoef(quiet, loud)[0, 1] > 0.999


def test_clean_changes_nothing(acoustics: AcousticLibrary) -> None:
    samples = _speech()
    for sample, audio in zip(samples, _in("clean", acoustics, samples), strict=True):
        assert audio is sample.audio


def test_a_room_adds_an_echo_and_keeps_time_and_level() -> None:
    click = np.zeros(10_000, dtype=np.float32)
    click[1_000] = 0.5
    response = np.zeros(4_000, dtype=np.float32)
    response[100], response[2_100] = 0.8, 0.4

    wet = add_room(click, response)

    assert wet.shape == click.shape
    assert int(np.argmax(wet)) == 1_000  # the word stays where it was
    assert wet[3_000] / wet[1_000] == pytest.approx(0.5, abs=0.01)
    assert rms(wet) == pytest.approx(rms(click), rel=0.01)


def test_waiting_adds_a_quiet_room_around_the_speech(acoustics: AcousticLibrary) -> None:
    (sample,) = _speech(1)
    (audio,) = _in("waiting", acoustics, [sample])
    start, size = 5 * 16_000, sample.audio.size

    assert audio.size == size + 2 * start
    assert np.corrcoef(audio[start : start + size], sample.audio)[0, 1] > 0.99
    assert 20 * np.log10(rms(sample.audio) / rms(audio[:start])) == pytest.approx(30, abs=6)
    assert rms(audio[-start:]) > 0


def test_waiting_never_makes_a_recording_longer_than_one_piece(acoustics: AcousticLibrary) -> None:
    speech = (0.05 * np.random.default_rng(1).standard_normal(26 * 16_000)).astype(np.float32)
    (audio,) = _in("waiting", acoustics, [MediaSpeechSample(0, speech, "a")])
    assert audio.size == 30 * 16_000


def test_silent_noises_are_an_error(
    acoustics: AcousticLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(acoustics, "read", lambda name: np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="silent"):
        _in("noise-5", acoustics, _speech(1))


def test_the_command_line_offers_every_condition() -> None:
    assert tuple(CONDITIONS) == cli._CONDITIONS


def test_recorded_clips_are_drawn_once_and_named(acoustics: AcousticLibrary) -> None:
    clips = recorded_clips(acoustics)
    assert sorted(str(clip.source) for clip in clips) == [
        "RVB2014_type1_noise_largeroom1_1",
        "noise-0",
        "noise-1",
        "noise-2",
    ]
    assert max(clip.seconds for clip in clips) == 15.0
    for clip in clips:
        assert clip.level_dbfs is not None
        assert 20 * np.log10(rms(clip.audio)) == pytest.approx(clip.level_dbfs, abs=0.1)
