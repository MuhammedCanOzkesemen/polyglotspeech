from __future__ import annotations

from pathlib import Path

import pytest

from polyglotspeech.eval import errors
from polyglotspeech.eval.compare import load_run

RESULTS = Path(__file__).resolve().parents[1] / "results" / "baseline-validation-36d303948781"


@pytest.mark.parametrize(
    ("reference", "hypothesis", "category"),
    [
        ("dziesięć", "10", errors.NUMBER),
        ("żółw", "zolw", errors.DIACRITICS),
        ("\u0131\u015f\u0131k", "isik", errors.DIACRITICS),
        ("domu", "domem", errors.ENDING),
        ("domu", "domowych", errors.OTHER),  # the ending is too long
        ("argentyna", "argentina", errors.SIMILAR),
        ("casa", "kasa", errors.SIMILAR),
        ("co", "to", errors.OTHER),
        ("kot", "pies", errors.OTHER),
    ],
)
def test_substitution_categories(reference: str, hypothesis: str, category: str) -> None:
    assert errors.substitution_category(reference, hypothesis) == category


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("a b c d", "", [errors.EMPTY]),
        ("a b c d e", "a b", [errors.TRUNCATED]),
        ("a b c d", "a b c d e f g h i", [errors.OVERLONG]),
        ("a b", "a b c d", []),  # twice as long, but only two extra words
        ("to jest kot i pies tu", "to jest to jest to jest", [errors.REPETITION]),
        ("nie nie nie", "nie nie nie", []),  # the speaker said it
        ("a b c", "a x c", []),
    ],
)
def test_decoding_failures(reference: str, hypothesis: str, expected: list[str]) -> None:
    assert errors.decoding_failures(reference, hypothesis) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Regression: E1 closed a quotation over and over on MLS until the token limit.
        ("\u201ea b c" + "\u201d" * 40, [errors.REPETITION]),
        ("A b c...", []),
    ],
)
def test_symbol_loops_are_found_in_the_raw_output(raw: str, expected: list[str]) -> None:
    assert errors.decoding_failures("a b c", "a b c", raw) == expected
    assert errors.decoding_failures("a b c", "", raw) == [errors.EMPTY, *expected]


def test_word_boundary_errors_count_merged_and_split_words() -> None:
    assert errors.word_boundary_errors("na pewno tak", "napewno tak") == 1
    assert errors.word_boundary_errors("naprawdę tak", "na prawdę tak") == 1
    assert errors.word_boundary_errors("na pewno", "na pewno") == 0


def test_substituted_pairs_follow_the_alignment() -> None:
    assert errors.substituted_pairs("a b c d", "a x y d e") == [("b", "x"), ("c", "y")]


def test_analysis_of_the_stored_baseline_accounts_for_every_substitution() -> None:
    run = load_run(RESULTS / "pl")
    profile = errors.analyze(run)
    rebuilt = sum(
        len(errors.substituted_pairs(u["reference_normalized"], u["hypothesis_normalized"]))
        for u in run.utterances
    )
    assert sum(profile["substitution_categories"].values()) == rebuilt
    assert profile["decoding_failures"][errors.EMPTY] == []
    assert all(row["count"] > 1 for row in profile["frequent_substitutions"])


def test_comparison_lists_changes_and_groups() -> None:
    baseline, candidate = load_run(RESULTS / "pl"), load_run(RESULTS / "pl")
    fixed = next(u for u in candidate.utterances if u["words"]["substitutions"] > 0)
    length = fixed["words"]["reference_length"]
    fixed["words"] = {
        "hits": length,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "reference_length": length,
    }

    report = errors.compare_errors(baseline, candidate)

    changes = report["changes"]
    assert (changes["utterances_better"], changes["utterances_worse"]) == (1, 0)
    assert changes["utterances_unchanged"] == 337
    assert changes["largest_improvements"][0]["row_index"] == fixed["row_index"]
    assert set(report["groups"]) == {"duration", "numbers"}
    assert sum(g["utterances"] for g in report["groups"]["duration"].values()) == 338


def test_groups_include_speakers_when_known() -> None:
    run = load_run(RESULTS / "pl")
    for utterance in run.utterances:
        utterance["speaker_id"] = "7"
    assert list(errors.compare_errors(run, run)["groups"]["speaker"]) == ["7"]
