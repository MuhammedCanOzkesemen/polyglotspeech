"""The choice among checkpoints, and each of the eight criteria, can fail."""

from __future__ import annotations

from typing import Any

import pytest

from polyglotspeech.eval.finetuning import EXPECTED, choose, judge, score

BEST = {"parliament": 6.0, "videos": 20.0, "English": 5.0}
SIZES = {"start": 1000.0, "trained": 1000.0}


def _rates(parliament: float, videos: float, english: float) -> dict[str, float]:
    return {"parliament": parliament, "videos": videos, "English": english}


def test_the_better_candidate_is_chosen() -> None:
    assert score(BEST, _rates(3.0, 10.0, 5.0)) == pytest.approx(0.5)
    candidates = {"a": _rates(6.0, 19.0, 5.0), "b": _rates(6.2, 16.0, 5.2)}
    assert choose(BEST, candidates) == "b"


@pytest.mark.parametrize(
    "rates",
    [
        BEST,  # as good as the start
        _rates(6.4, 10.0, 5.0),  # parliament is worse
        _rates(5.0, 10.0, 5.4),  # English is worse
        _rates(6.2, 19.9, 5.0),  # worse on average
    ],
)
def test_no_candidate_is_an_answer(rates: dict[str, float]) -> None:
    assert choose(BEST, {"only": rates}) is None


def _rows() -> list[dict[str, Any]]:
    """As many recordings as the table needs, with a trained model that meets every limit."""
    rows = []
    for name, count in EXPECTED.items():
        for number in range(count):
            said = "" if name == "sounds" else "raz dwa trzy cztery pięć"
            short = name == "commands" and number < 360
            said = "raz dwa" if short else said
            wrong = "" if name == "sounds" else said.replace("raz", "nic")
            start = wrong if number % 5 == 0 else said
            trained = wrong if number % (10 if name == "commands" else 5) == 0 else said
            rows.append(
                {
                    "set": name,
                    "group": f"{number % 40}",
                    "said": said,
                    "short": short,
                    "read_before": number < 600,
                    "start": {"text": start, "loop": False, "seconds": 0.1},
                    "trained": {"text": trained, "loop": False, "seconds": 0.1},
                }
            )
    return rows


def _spoil(
    rows: list[dict[str, Any]], name: str, count: int, text: str, short: bool = False
) -> None:
    """Change the first ``count`` right texts of the trained model."""
    members = [r for r in rows if r["set"] == name and r["short"] == short]
    for row in [r for r in members if r["trained"]["text"] == r["said"]][:count]:
        row["trained"]["text"] = text


def test_a_good_model_meets_every_criterion() -> None:
    result = judge(_rows(), SIZES)
    assert result["complete"]
    assert result["success"]
    assert all(result["met"].values())
    assert len(result["met"]) == 8
    assert result["sets"]["commands"]["wrong"] == [373, 187]
    assert result["commands_never_read_by_nano"]["recordings"] == 1264
    assert result["sets"]["commands"]["interval"][1] < 0


def test_earlier_commands_are_reported_but_decide_nothing() -> None:
    rows = _rows()
    bad = {"text": "nic nic nic", "loop": True, "seconds": 9.0}
    rows += [row | {"set": "earlier commands", "trained": bad} for row in rows[400:560]]
    result = judge(rows, SIZES)
    assert result["success"]
    assert result["sets"]["commands"]["recordings"] == 1864
    assert result["all_commands"]["recordings"] == 2024


@pytest.mark.parametrize(
    ("change", "missed"),
    [
        (lambda rows: _spoil(rows, "commands", 160, "nic dwa trzy cztery pięć"), "1"),
        (lambda rows: _spoil(rows, "commands", 40, "nic dwa", short=True), "2"),
        (lambda rows: _spoil(rows, "commands", 3, "", short=True), "3"),
        (lambda rows: _spoil(rows, "sentences", 6, "nic dwa trzy cztery pięć"), "4"),
        (lambda rows: _spoil(rows, "books", 9, "nic dwa trzy cztery pięć"), "4"),
        (lambda rows: _spoil(rows, "telephone", 15, "nic dwa trzy cztery pięć"), "5"),
        (lambda rows: _spoil(rows, "English", 7, "nic dwa trzy cztery pięć"), "6"),
        (lambda rows: _spoil(rows, "sounds", 3, "tak"), "7"),
        (lambda rows: rows[0]["trained"].update(loop=True), "8"),
        (lambda rows: [row["trained"].update(seconds=0.11) for row in rows], "8"),
    ],
)
def test_every_criterion_can_fail(change: Any, missed: str) -> None:
    rows = _rows()
    change(rows)
    result = judge(rows, SIZES)
    assert [name[0] for name, met in result["met"].items() if not met] == [missed]
    assert not result["success"]


def test_a_larger_model_fails() -> None:
    assert not judge(_rows(), SIZES | {"trained": 1060.0})["met"]["8 loops, speed, size"]


def test_an_incomplete_table_is_no_success() -> None:
    result = judge(_rows()[1:], SIZES)
    assert all(result["met"].values())
    assert not result["success"]
