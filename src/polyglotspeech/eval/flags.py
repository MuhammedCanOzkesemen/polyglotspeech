"""Does a confidence find bad transcripts that checks without it miss? (experiment C1)

A threshold always looks good on the data that set it. So half of the sentences set it and the
other half, which it has never seen, shows what it is worth.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from polyglotspeech.data.conversations import SHORT_SECONDS
from polyglotspeech.eval.compare import REPLICATES, SEED, Run
from polyglotspeech.eval.robust_choice import word_errors
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.checks import check_output

BAD_WER = 0.3  # more wrong words make a transcript bad
MAX_FALSE_ALARMS = 0.05  # that the confidence may add while the threshold is set
MAX_FALSE_ALARMS_SEEN = 0.075  # and on the other half
MIN_EXTRA_FOUND = 0.2
MIN_BAD = 20

USEFUL = "useful"
NOT_USEFUL = "not useful"
NOT_DECIDED = "not decided"


def _row(utterance: Mapping[str, Any], language: Language) -> dict[str, Any]:
    # The whole recording counts as speech here, because a run does not store what was detected.
    warnings = check_output(utterance["hypothesis"], utterance["duration_seconds"], language)
    words = int(utterance["words"]["reference_length"])
    return {
        "sentence": utterance["sample_id"],
        "bad": word_errors(utterance, capped=True) > BAD_WER * words,
        "checks": bool(warnings),
        "confidence": utterance["confidence"],
    }


def _threshold(rows: Sequence[Mapping[str, Any]]) -> float:
    """The highest value that adds a false alarm on at most the allowed share of good texts."""
    good = [row for row in rows if not row["bad"]]
    unnoticed = sorted(row["confidence"] for row in good if not row["checks"])
    allowed = int(MAX_FALSE_ALARMS * len(good))
    if not unnoticed:
        return 0.0
    return float(unnoticed[min(allowed, len(unnoticed) - 1)])


def _found(rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    checks = [bool(row["checks"]) for row in rows]
    both = [row["checks"] or row["confidence"] < threshold for row in rows]
    count = max(len(rows), 1)
    return {"texts": len(rows), "checks": sum(checks) / count, "with_confidence": sum(both) / count}


def confidence_value(runs: Sequence[Run]) -> dict[str, Any]:
    """Judge the confidence of one model from its runs in several conditions.

    Raises:
        ValueError: If a run has no confidences or the runs are of different models or languages.
    """
    configs = [run.summary["config"] for run in runs]
    if len({(c["language"], c["model"]["repo_id"], c["engine"]) for c in configs}) != 1:
        raise ValueError("The runs must be of one model, engine and language")
    language = Language(configs[0]["language"])
    rows = []
    for run in runs:
        for utterance in run.utterances:
            if utterance["duration_seconds"] < SHORT_SECONDS:
                continue
            if utterance["confidence"] is None:
                if utterance["hypothesis"]:
                    raise ValueError("A run has no confidences")
                utterance = {**utterance, "confidence": 0.0}  # no text at all
            rows.append(_row(utterance, language))

    sentences = sorted({row["sentence"] for row in rows})
    setting = set(sentences[::2])
    threshold = _threshold([row for row in rows if row["sentence"] in setting])
    tested = [row for row in rows if row["sentence"] not in setting]
    bad = [row for row in tested if row["bad"]]
    bad_found = _found(bad, threshold)
    false_alarms = _found([row for row in tested if not row["bad"]], threshold)
    extra = bad_found["with_confidence"] - bad_found["checks"]
    low, high = _extra_interval(bad, threshold)
    added = false_alarms["with_confidence"] - false_alarms["checks"]
    if len(bad) < MIN_BAD:
        conclusion = NOT_DECIDED
    elif extra >= MIN_EXTRA_FOUND and low > 0 and added <= MAX_FALSE_ALARMS_SEEN:
        conclusion = USEFUL
    else:
        conclusion = NOT_USEFUL
    return {
        "conclusion": conclusion,
        "threshold": threshold,
        "bad_texts": bad_found,
        "good_texts": false_alarms,
        "extra_found": extra,
        "extra_found_interval_95": [low, high],
        "false_alarms_added": added,
    }


def _extra_interval(bad: Sequence[Mapping[str, Any]], threshold: float) -> tuple[float, float]:
    """Interval of the additional share, with whole sentences drawn."""
    if not bad:
        return 0.0, 0.0
    sentences: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for row in bad:
        entry = sentences[row["sentence"]]
        entry[0] += 1
        entry[1] += not row["checks"] and row["confidence"] < threshold
    table = np.array(list(sentences.values()), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    draws = table[rng.integers(0, len(table), size=(REPLICATES, len(table)))].sum(axis=1)
    low, high = np.percentile(draws[:, 1] / draws[:, 0], [2.5, 97.5])
    return float(low), float(high)
