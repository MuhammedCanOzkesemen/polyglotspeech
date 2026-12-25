from __future__ import annotations

import pytest

from polyglotspeech.eval.live import (
    Reading,
    Shown,
    changed_words,
    common_beginning,
    first_time,
    replay,
    word_delays,
    wrong_words,
)


def _readings(*texts: str, seconds: float = 0.1) -> dict[int, Reading]:
    return {n: Reading(tuple(t.split()), seconds) for n, t in enumerate(texts, start=1)}


FINAL = Reading(("ala", "ma", "kota"), 0.2)


def test_words_are_fixed_when_two_attempts_agree() -> None:
    result = replay(_readings("a", "ala", "ala na", "ala ma"), FINAL, 2.2, 0.5)
    assert [s.words for s in result.shown] == [("a",), ("ala",), ("ala", "na"), ("ala", "ma")]
    assert [s.fixed for s in result.shown] == [0, 0, 1, 1]
    assert [s.at for s in result.shown] == pytest.approx([0.6, 1.1, 1.6, 2.1])
    assert result.final_at == pytest.approx(2.4)
    assert result.computing_seconds == pytest.approx(0.4)


def test_a_fixed_word_stays_even_if_a_later_attempt_disagrees() -> None:
    result = replay(_readings("on ma", "on ma", "ona ma psa"), FINAL, 1.6, 0.5)
    assert result.shown[-1].words == ("on", "ma", "psa")
    assert result.shown[-1].fixed == 2


def test_a_slow_machine_skips_attempts_and_delays_the_final_text() -> None:
    result = replay(_readings("a", "b", "c", "d", "e", seconds=1.2), FINAL, 2.6, 0.5)
    # 0.5 to 1.7 s with the first 0.5 s, then 1.7 to 2.9 s with the first 1.5 s.
    assert [s.words for s in result.shown] == [("a",), ("c",)]
    assert result.final_at == pytest.approx(2.9 + 0.2)


def test_the_interval_is_kept() -> None:
    result = replay(_readings("a", "b", "c", "d", "e"), FINAL, 2.9, 1.0)
    assert [s.words for s in result.shown] == [("b",), ("d",)]


def test_nothing_is_transcribed_before_somebody_speaks() -> None:
    readings = {
        1: Reading(("and",), 0.1, speech=False, detector_seconds=0.01),
        2: Reading(("ala",), 0.1, speech=True, detector_seconds=0.01),
    }
    gated = replay(readings, FINAL, 1.4, 0.5)
    assert [s.words for s in gated.shown] == [("ala",)]
    assert gated.attempts == 1
    assert gated.computing_seconds == pytest.approx(0.12)
    assert len(replay(readings, FINAL, 1.4, 0.5, gate=False).shown) == 2


def test_a_recording_shorter_than_the_interval_has_only_the_final_text() -> None:
    result = replay({}, FINAL, 0.4, 0.5)
    assert result.shown == ()
    assert result.final_at == pytest.approx(0.6)


def test_changes_are_counted_up_to_the_final_text() -> None:
    shown = [Shown(1, ("a", "b"), 0), Shown(2, ("a", "c", "d"), 0)]
    assert changed_words(shown, ("a", "c", "e")) == 2  # b, d
    assert changed_words([], ("a",)) == 0
    # The streaming model writes parts of words, which is no change.
    assert changed_words([Shown(1, ("a", "ko"), 2)], ("a", "kota", "ma")) == 0
    assert changed_words([Shown(1, ("a", "ko"), 2)], ("a",)) == 1


def test_missing_words_are_no_mistake_while_somebody_speaks() -> None:
    reference = ("ala", "ma", "kota", "i", "psa")
    assert wrong_words(("ala", "ma"), reference) == 0
    assert wrong_words(("ala", "na"), reference) == 1
    assert wrong_words(("ola", "ala", "ma", "kota"), reference) == 1
    assert wrong_words(("ala", "kota"), reference) == 1
    assert wrong_words((), reference) == 0
    assert wrong_words(("a", "b"), ()) == 2


def test_times_of_words() -> None:
    shown = [Shown(1.0, (), 0), Shown(2.0, ("a", "x"), 0), Shown(3.0, ("a", "b"), 1)]
    assert first_time(shown) == 2.0
    assert first_time(shown, fixed=True) == 3.0
    assert first_time([]) is None
    # Spoken until 1.5 s and 2.5 s; on the screen for good since 2 s and 3 s.
    assert word_delays(shown, 0.5, 2.5) == pytest.approx([0.5, 0.5])
    # A word that disappears and comes back counts from its return.
    back = [Shown(1.0, ("a",), 0), Shown(2.0, ("b",), 0), Shown(3.0, ("a",), 0)]
    assert word_delays(back, 0.0, 1.0) == pytest.approx([2.0])
    assert word_delays([], 0.0, 1.0) == []


def test_common_beginning() -> None:
    assert common_beginning(("a", "b"), ("a", "c")) == 1
    assert common_beginning((), ("a",)) == 0
