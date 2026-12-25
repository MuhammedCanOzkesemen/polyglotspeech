from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglotspeech.data.slurp import read_slurp
from polyglotspeech.eval.entities import (
    Count,
    Mention,
    WordList,
    by_speaker,
    count,
    f1_interval,
    first_half,
    loss,
    read_marks,
)
from polyglotspeech.languages import Language

PL = Language.POLISH
ALL = ("person", "place", "date", "time", "organisation")


def test_marks_are_read_and_other_kinds_are_kept_apart() -> None:
    marked = read_marks(
        "graj [artist_name : Santanę] [date : jutro] w [place_name : Nowym Sączu]", PL
    )
    assert marked.text == "graj Santanę jutro w Nowym Sączu"
    assert marked.mentions == (Mention("date", ("jutro",)), Mention("place", ("nowym", "sączu")))
    assert marked.other == (("santanę",),)


def test_right_wrong_missing_and_ignored_finds() -> None:
    marked = read_marks("[person : ania] i [person : ania] jutro w [media_type : radio zet]", PL)
    finds = [Mention("person", ("ania",)), Mention("date", ("jutro",))]
    ignored = Mention("organisation", ("zet",))
    assert count(marked, [*finds, ignored], ALL) == Count(right=1, found=2, marked=2)
    assert count(marked, finds, ["date"]) == Count(right=0, found=1, marked=0)


def test_overlap_accepts_other_borders_once() -> None:
    marked = read_marks("obudź mnie o [time : piątej rano]", PL)
    finds = [Mention("time", ("o", "piątej")), Mention("time", ("rano",))]
    assert count(marked, finds, ALL).right == 0
    assert count(marked, finds, ALL, overlap=True) == Count(1, 2, 1)


def test_scores() -> None:
    value = Count(right=6, found=8, marked=12)
    assert (value.precision, value.recall, value.f1) == (0.75, 0.5, 0.6)
    assert Count().f1 == Count().precision == Count().recall == 0


def test_word_list_takes_the_longest_known_words() -> None:
    known = [
        "[date : w poniedziałek] [date : poniedziałek]",
        "[place_name : dom] dom dom",
        "dom",
        "dom",
    ]
    words = WordList([read_marks(text, PL) for text in known], PL)
    # "dom" is a place in one of three sentences only.
    assert words.find("Dom, w poniedziałek!") == [Mention("date", ("w", "poniedziałek"))]
    assert WordList([], PL).find("dom") == []


def test_interval_and_paired_difference() -> None:
    good = {str(n): Count(8, 10, 10) for n in range(20)}
    poor = {str(n): Count(4, 10, 10) for n in range(20)}
    assert f1_interval(good) == pytest.approx((0.8, 0.8))
    assert f1_interval(good, poor) == pytest.approx((0.4, 0.4))
    mixed = {str(n): Count(n % 10, 10, 10) for n in range(20)}
    low, high = f1_interval(mixed)
    assert low < 0.45 < high


def test_speakers_are_divided_once_and_always_equally() -> None:
    names = [f"speaker {n}" for n in range(11)]
    half = first_half(names)
    assert len(half) == 5
    assert half == first_half(reversed(names * 2))


@pytest.mark.parametrize(
    ("written", "reason"),
    [
        ("zadzwoń do anny", "only the words around it"),
        ("zadzwoń do anna o 5", "number format"),
        ("zadzwoń do annę", "only the ending"),
        ("zadzwoń do", "a word is missing"),
        ("zadzwoń do hanki", "a word is wrong"),
    ],
)
def test_reasons_of_a_loss(written: str, reason: str) -> None:
    said = ("zadzwoń", "do", "anny")
    assert loss(Mention("person", ("anny",)), tuple(written.split()), said) == reason


def test_counts_of_a_speaker_are_added() -> None:
    marked = read_marks("[date : jutro]", PL)
    rows = [("a", marked), ("b", marked), ("a", marked)]
    found = [[Mention("date", ("jutro",))], [], []]
    counts = by_speaker(rows, found, lambda s, m: count(s, m, ALL))
    assert counts == {"a": Count(1, 1, 2), "b": Count(0, 0, 1)}


def test_slurp_uses_the_headset_and_leaves_out_unclear_marks() -> None:
    def row(text: str, marks: str, *files: str) -> str:
        recordings = [{"file": name} for name in files]
        content = {"sentence": text, "sentence_annotation": marks, "recordings": recordings}
        return json.dumps(content)

    lines = [
        row("wake me tomorrow", "wake me [date : tomorrow]", "a.flac", "a-headset.flac"),
        row("wake me", "wake me", "b.flac"),
        row("wake me", "wake her", "c-headset.flac"),
    ]
    metadata = {"1": {"recordings": {n: {"usrid": "FO-1"} for n in ("a-headset.flac",)}}}
    (only,) = read_slurp(lines, metadata)
    assert (only.speaker_id, only.recording) == ("FO-1", "a-headset.flac")
    assert only.marked == "wake me [date : tomorrow]"


@pytest.mark.parametrize("language", ["pl", "en"])
def test_the_published_result_misses_the_limit_that_was_fixed_before(language: str) -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "results" / "entity-result-dc708e6" / f"{language}.json"
    result = json.loads(path.read_text("utf-8"))
    assert result["trial"] is False
    written = result["models"]["gliner"]["C"]
    assert written["main"]["f1"] < 0.70
    assert written["better_than_words"][0] > 0
    document = (root / "docs" / "entities-result.md").read_text("utf-8")
    assert f"{written['main']['f1']:.3f}" in document
