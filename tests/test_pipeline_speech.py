from __future__ import annotations

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from polyglotspeech.eval.robustness import non_speech_clips
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.speech import (
    DETECTION_SETTINGS,
    DetectionMode,
    Piece,
    Segment,
    SileroDetector,
    SpeechSettings,
    at_level,
    find_speech,
    join_segments,
    needs_confirmation,
)

RATE = 16_000
CHUNK = 512  # samples per decision of Silero VAD at 16 kHz


def _segments(*seconds: tuple[float, float]) -> list[Segment]:
    return [Segment(round(start * RATE), round(end * RATE)) for start, end in seconds]


def _scripted_detector(speech: list[tuple[float, float]], seconds: float) -> SileroDetector:
    """The real rules for segments, with prepared probabilities instead of the network."""
    times = np.arange(0, seconds * RATE, CHUNK) / RATE
    probabilities = [float(any(start <= t < end for start, end in speech)) for t in times]
    return SileroDetector(lambda audio: probabilities)


def test_the_network_gives_the_published_score_for_silence() -> None:
    pytest.importorskip("torch")
    from polyglotspeech.pipeline.silero import load_network

    # https://github.com/snakers4/silero-vad/issues/846 reports 0.0108 for both official models.
    # scripts/check_silero.py compares complete recordings.
    scores = load_network()(np.zeros(CHUNK + 1, dtype=np.float32))
    assert len(scores) == 2  # an incomplete chunk counts
    assert scores[0] == pytest.approx(0.0108, abs=1e-4)


def test_loading_keeps_the_thread_count_of_the_process() -> None:
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        SileroDetector.load()
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


def test_generated_audio_without_speech_is_not_speech() -> None:
    pytest.importorskip("torch")
    detector = SileroDetector.load()
    found = [
        (clip.kind, clip.level_dbfs) for clip in non_speech_clips() if detector.detect(clip.audio)
    ]
    assert found == []


def test_speech_is_padded_and_short_sounds_are_ignored() -> None:
    pytest.importorskip("torch")
    detector = _scripted_detector([(1.0, 2.0), (4.0, 4.1)], seconds=6.0)

    segments = detector.detect(np.zeros(6 * RATE, dtype=np.float32))

    assert len(segments) == 1
    assert segments[0].start / RATE == pytest.approx(0.7, abs=0.05)
    assert segments[0].end / RATE == pytest.approx(2.3, abs=0.05)


def test_long_speech_is_cut_at_a_pause() -> None:
    pytest.importorskip("torch")
    # Four silent chunks (128 ms) do not end a segment, but they are the place to cut it.
    detector = _scripted_detector([(0.0, 20.0), (20.128, 45.0)], seconds=45.0)

    pieces = join_segments(detector.detect(np.zeros(45 * RATE, dtype=np.float32)))

    assert len(pieces) == 2
    assert all(piece.end - piece.start <= 30 * RATE for piece in pieces)
    assert pieces[0].end / RATE == pytest.approx(20.064, abs=0.01)


def test_segments_with_short_pauses_become_one_piece() -> None:
    # Padded segments: a gap of 1.4 s in the list is a pause of 2 s in the recording.
    pieces = join_segments(_segments((0.7, 3.0), (4.4, 6.0), (7.5, 9.0)))

    assert [(p.start / RATE, p.end / RATE) for p in pieces] == [(0.7, 6.0), (7.5, 9.0)]
    assert [p.speech_seconds for p in pieces] == pytest.approx([3.9, 1.5])


def test_pieces_fit_into_one_window() -> None:
    pieces = join_segments(_segments((0, 20), (20.5, 40), (41, 50)))
    assert [(p.start / RATE, p.end / RATE) for p in pieces] == [(0, 20), (20.5, 50)]


def test_a_segment_over_the_limit_is_still_divided() -> None:
    pieces = join_segments(_segments((1, 8)), SpeechSettings(max_piece_seconds=3))
    assert [(p.start / RATE, p.end / RATE) for p in pieces] == [(1, 4), (4, 7), (7, 8)]


def test_no_speech_gives_no_pieces() -> None:
    assert join_segments([]) == []


def _rms(audio: npt.NDArray[np.float32]) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def test_the_detector_hears_quiet_and_loud_recordings_alike() -> None:
    heard: list[npt.NDArray[np.float32]] = []

    def predict(audio: npt.NDArray[np.float32]) -> list[float]:
        heard.append(audio)
        return [1.0] * (audio.size // CHUNK)

    tone = np.sin(np.arange(2 * RATE) / 5).astype(np.float32)
    detector = SileroDetector(predict, DETECTION_SETTINGS[DetectionMode.LEVELED])
    for loudness in (0.001, 0.5):
        detector.detect(tone * np.float32(loudness))

    assert [_rms(audio) for audio in heard] == pytest.approx([0.1, 0.1], rel=1e-3)


def test_the_level_is_limited_by_clipping_and_silence_stays_silent() -> None:
    click = np.zeros(RATE, dtype=np.float32)
    assert at_level(click, -20.0) is click
    click[100] = 0.5
    assert np.abs(at_level(click, -20.0)).max() == pytest.approx(1.0)


def test_a_segment_knows_how_sure_the_detector_was() -> None:
    pytest.importorskip("torch")
    probabilities = [0.0] * 40 + [0.6, 0.8, 0.7, 0.6] + [0.0] * 40
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    detector = SileroDetector(lambda audio: probabilities, settings)
    (segment,) = detector.detect(np.ones(len(probabilities) * CHUNK, dtype=np.float32))
    assert segment.probability == 0.8


@pytest.mark.parametrize(
    ("seconds", "probability", "expected"),
    [(0.8, 0.9, True), (0.8, 0.98, False), (2.0, 0.6, False)],
)
def test_only_short_and_unclear_speech_is_confirmed(
    seconds: float, probability: float, expected: bool
) -> None:
    pieces = [Piece(0, round(seconds * RATE), seconds, probability)]
    settings = replace(DETECTION_SETTINGS[DetectionMode.ANSWERS], confirm_below=0.98)
    assert needs_confirmation(pieces, settings, Language.POLISH) is expected
    assert not needs_confirmation(pieces, settings, Language.TURKISH)
    assert not needs_confirmation(pieces, SpeechSettings(), Language.POLISH)
    for unchanged in DETECTION_SETTINGS.values():
        assert not needs_confirmation(pieces, unchanged, Language.POLISH)
    assert not needs_confirmation([], settings, Language.POLISH)


def _found(mode: DetectionMode, seconds: float, *speech: tuple[float, float]) -> list[Piece]:
    probabilities = _scripted_detector(list(speech), seconds)._predict
    detector = SileroDetector(probabilities, DETECTION_SETTINGS[mode])
    return find_speech(detector, np.ones(round(seconds * RATE), dtype=np.float32))


def test_the_gate_keeps_everything_or_nothing() -> None:
    speech = ((1.0, 3.0), (8.0, 9.0))
    trimmed = _found(DetectionMode.LEVELED, 12, *speech)
    (whole,) = _found(DetectionMode.GATE, 12, *speech)

    assert len(trimmed) == 2
    assert (whole.start, whole.end) == (0, 12 * RATE)
    # The output checks still compare the text with the length of the speech.
    assert whole.speech_seconds == pytest.approx(sum(p.speech_seconds for p in trimmed))
    assert _found(DetectionMode.GATE, 12) == []


def test_the_gate_cuts_a_recording_that_does_not_fit_into_one_piece() -> None:
    speech = ((1.0, 20.0), (25.0, 44.0))
    assert _found(DetectionMode.GATE, 45, *speech) == _found(DetectionMode.LEVELED, 45, *speech)


def test_a_short_answer_is_heard_and_cut_out() -> None:
    answer = (5.0, 5.2)
    assert _found(DetectionMode.GATE, 10, answer) == []
    (piece,) = _found(DetectionMode.ANSWERS, 10, answer)
    assert 4.6 * RATE < piece.start < piece.end < 5.6 * RATE


def test_a_sentence_is_not_cut() -> None:
    sentence = (5.0, 8.0)
    assert _found(DetectionMode.ANSWERS, 10, sentence) == _found(DetectionMode.GATE, 10, sentence)
