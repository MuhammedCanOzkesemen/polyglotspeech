from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from polyglotspeech.eval.robustness import non_speech_clips
from polyglotspeech.pipeline.speech import (
    Segment,
    SileroDetector,
    SpeechSettings,
    join_segments,
)

RATE = 16_000
CHUNK = 512  # samples per decision of Silero VAD at 16 kHz


def _segments(*seconds: tuple[float, float]) -> list[Segment]:
    return [Segment(round(start * RATE), round(end * RATE)) for start, end in seconds]


class ScriptedVad:
    """Stands in for the neural network: returns prepared probabilities, chunk by chunk."""

    def __init__(self, probabilities: Sequence[float]) -> None:
        self._probabilities = probabilities
        self._position = 0

    def reset_states(self) -> None:
        self._position = 0

    def __call__(self, chunk: Any, sampling_rate: int) -> Any:
        import torch

        assert (chunk.shape, sampling_rate) == ((CHUNK,), RATE)
        self._position += 1
        return torch.tensor(self._probabilities[self._position - 1])


def _scripted_detector(speech: list[tuple[float, float]], seconds: float) -> SileroDetector:
    from silero_vad import get_speech_timestamps

    times = np.arange(0, seconds * RATE, CHUNK) / RATE
    probabilities = [float(any(start <= t < end for start, end in speech)) for t in times]
    return SileroDetector(ScriptedVad(probabilities), get_speech_timestamps)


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
    found = [clip.name for clip in non_speech_clips() if detector.detect(clip.audio)]
    assert found == []


def test_speech_is_padded_and_short_sounds_are_ignored() -> None:
    pytest.importorskip("torch")
    detector = _scripted_detector([(1.0, 2.0), (4.0, 4.1)], seconds=6.0)

    segments = detector.detect(np.zeros(6 * RATE, dtype=np.float32))

    assert len(segments) == 1
    assert segments[0].start / RATE == pytest.approx(0.7, abs=0.05)
    assert segments[0].end / RATE == pytest.approx(2.3, abs=0.05)


def test_a_second_recording_is_not_influenced_by_the_first() -> None:
    pytest.importorskip("torch")
    detector = _scripted_detector([(1.0, 2.0)], seconds=3.0)
    audio = np.zeros(3 * RATE, dtype=np.float32)
    assert detector.detect(audio) == detector.detect(audio)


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
