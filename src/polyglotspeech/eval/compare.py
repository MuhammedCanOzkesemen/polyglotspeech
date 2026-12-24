"""Paired comparison of two evaluation runs with a cluster bootstrap.

Recordings of one FLEURS sentence, or neighbouring segments of one audiobook chapter, tend to
be right or wrong together. Treating them as independent makes confidence intervals too narrow
(Bisani and Ney, 2004; Liu and Peng, 2020, "Statistical Testing on ASR Performance via Blockwise
Bootstrap"), so whole groups of dependent utterances are resampled. Groups are identified by
``sample_id``: the sentence in FLEURS, a block of consecutive segments in MLS.

Both systems are scored on the same draw of groups (a paired design): what makes an utterance
hard affects both and cancels out in the difference. If the runs record speakers, groups are
drawn within each speaker (a stratified bootstrap): the interval then holds for these speakers
and says nothing about new ones.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.whisper import default_precision
from polyglotspeech.eval.run import SUMMARY_FILE, UTTERANCES_FILE

REPLICATES = 10_000
CONFIDENCE = 0.95
SEED = 20_261_221
# Block lengths (in segments) of the sensitivity analysis; the main analysis uses 10.
SENSITIVITY_BLOCKS = (5, 20)
# Percentile intervals from very few groups are unreliable, so they are refused.
MIN_CLUSTERS = 20

BETTER = "better"  # the whole interval of the difference is below 0
WORSE = "worse"  # the whole interval is above 0
INCONCLUSIVE = "inconclusive"  # the interval contains 0: no difference shown (not "equal")

# Settings that change the numbers for reasons other than the model under test.
# The base model is checked separately (see check_comparable).
_MUST_MATCH = (
    "language",
    "split",
    "dataset",
    "normalizer_version",
    "decoding",
    "limit",
    "babble_snr_db",
    "condition",
    "word_replacements",
)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


class ComparisonError(ValueError):
    """Two runs cannot be compared, or a run directory is not usable."""


@dataclass(frozen=True, slots=True)
class Run:
    """A stored evaluation run (see :mod:`polyglotspeech.eval.run`), ordered by row index."""

    summary: dict[str, Any]
    utterances: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with its percentile bootstrap interval."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class ErrorRateComparison:
    """Error rates of two systems on the same utterances. Differences: candidate - baseline."""

    baseline: Interval
    candidate: Interval
    difference: Interval
    relative_change: Interval
    conclusion: str
    clusters: int
    strata: int


def load_run(directory: Path) -> Run:
    """Read a run directory written by :func:`polyglotspeech.eval.run.write_run`."""
    try:
        summary = json.loads((directory / SUMMARY_FILE).read_text(encoding="utf-8"))
        with (directory / UTTERANCES_FILE).open(encoding="utf-8") as handle:
            utterances = [json.loads(line) for line in handle]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"{directory} is not a readable evaluation run: {error}") from error
    return Run(summary, sorted(utterances, key=lambda u: int(u["row_index"])))


def _long_recordings(run: Run) -> int:
    """Recordings over 30 s. One of unknown length counts as long."""
    return sum(bool(utterance.get("long_form", True)) for utterance in run.utterances)


def long_audio_difference(baseline: Run, candidate: Run) -> dict[str, Any] | None:
    """The two ways of handling audio over 30 s and how many recordings they concern.

    None if both runs handle it the same way. With 0 recordings the difference has no effect.
    """
    ways = [
        (run.summary["config"].get("decoding") or {}).get("long_form")
        for run in (baseline, candidate)
    ]
    if ways[0] == ways[1]:
        return None
    return {"long_form": ways, "recordings": max(map(_long_recordings, (baseline, candidate)))}


def check_comparable(baseline: Run, candidate: Run) -> None:
    """Raise :class:`ComparisonError` unless the runs scored the same utterances the same way.

    An adapter is compared with exactly the base model it was merged into; otherwise the
    difference would mix the effect of the adapter with that of another model.

    How audio over 30 s is handled (``long_form``) belongs to the model, so two models may differ
    in it. The same model in two engines may differ in it only if no recording of either run is
    that long, because then the setting had no part in any text. The recordings decide this, not
    the configuration, and a run that does not say how long they were counts as having long ones.
    Beam size and token limit must always match.
    """
    models = [run.summary["config"].get("model") for run in (baseline, candidate)]
    long_recordings = [_long_recordings(run) for run in (baseline, candidate)]
    for key in _MUST_MATCH:
        ours, theirs = baseline.summary["config"].get(key), candidate.summary["config"].get(key)
        if key == "decoding" and (models[0] != models[1] or not any(long_recordings)):
            ours, theirs = ({**(d or {}), "long_form": None} for d in (ours, theirs))
        if ours != theirs:
            raise ComparisonError(f"The runs differ in {key}: {ours!r} and {theirs!r}")
    if candidate.summary["config"].get("adapter") and models[0] != models[1]:
        raise ComparisonError(f"The runs differ in the base model: {models[0]} and {models[1]}")
    for field in ("row_index", "sample_id", "speaker_id", "position", "reference_normalized"):
        # Runs stored before a field was added do not have it.
        ours = [u.get(field) for u in baseline.utterances]
        if ours != [u.get(field) for u in candidate.utterances]:
            raise ComparisonError(f"The runs do not contain the same utterances ({field} differs)")


def _detection_mode(run: Run) -> str | None:
    """Runs from before the mode was recorded used the only one that existed."""
    config = run.summary["config"]
    return (config.get("detection_mode") or "trim") if config.get("voice_detection") else None


def environment_differences(baseline: Run, candidate: Run) -> dict[str, list[Any]]:
    """Recorded settings that differ and can shift results slightly (GPU, versions, batch size).

    They do not prevent a comparison, but a small difference between the systems should not be
    credited to the model while this is not empty.
    """

    def flatten(run: Run) -> dict[str, Any]:
        environment = run.summary["environment"]
        packages = {f"package {k}": v for k, v in environment["packages"].items()}
        return {
            "python": environment["python"],
            "platform": environment["platform"],
            "device": environment["device"],
            "device_name": environment["device_name"],
            "installed_commit": environment.get("installed_commit"),
            "batch_size": run.summary["config"]["batch_size"],
            # Runs stored before the precision was recorded used the default of their device.
            "precision": run.summary["config"].get("precision")
            or default_precision(environment["device"]),
            "engine": run.summary["config"].get("engine") or "transformers",
            "voice_detection": bool(run.summary["config"].get("voice_detection")),
            **packages,
        }

    ours, theirs = flatten(baseline), flatten(candidate)
    return {
        key: [ours.get(key), theirs.get(key)]
        for key in sorted(ours.keys() | theirs.keys())
        if ours.get(key) != theirs.get(key)
    }


def cluster_totals(
    utterances: Sequence[Mapping[str, Any]], values: npt.ArrayLike
) -> tuple[IntArray, IntArray]:
    """Sum per-utterance values (one row each) by group.

    Returns:
        The totals (groups x columns) and the stratum index of every group.
    """
    keys = [(str(u.get("speaker_id") or ""), int(u["sample_id"])) for u in utterances]
    groups = sorted(set(keys))
    position = {key: i for i, key in enumerate(groups)}
    table = np.asarray(values, dtype=np.int64)
    totals = np.zeros((len(groups), table.shape[1]), dtype=np.int64)
    np.add.at(totals, [position[key] for key in keys], table)
    strata = {name: i for i, name in enumerate(sorted({group[0] for group in groups}))}
    return totals, np.array([strata[group[0]] for group in groups], dtype=np.int64)


def resample(
    totals: IntArray, strata: IntArray, replicates: int, rng: np.random.Generator
) -> IntArray:
    """Bootstrap totals (replicates x columns): draw groups with replacement per stratum."""
    result = np.zeros((replicates, totals.shape[1]), dtype=np.int64)
    for stratum in np.unique(strata):
        members = totals[strata == stratum]
        draws = rng.integers(0, len(members), size=(replicates, len(members)))
        result += members[draws].sum(axis=1)
    return result


def bootstrap_interval(
    estimate: float, replicates: FloatArray, confidence: float = CONFIDENCE
) -> Interval:
    """The percentile interval of bootstrap replicates."""
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(replicates, [tail, 100 - tail])
    return Interval(estimate, float(low), float(high))


def compare_error_rates(
    baseline: Run,
    candidate: Run,
    unit: str = "words",
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> ErrorRateComparison:
    """Compare corpus WER (``unit="words"``) or CER (``unit="chars"``) of two runs.

    The conclusion follows from the interval of the difference alone. Overlap of the two
    systems' own intervals is not a test: they ignore the pairing.
    """
    check_comparable(baseline, candidate)

    def errors(utterance: dict[str, Any]) -> int:
        counts = utterance[unit]
        return int(counts["substitutions"] + counts["deletions"] + counts["insertions"])

    table = [
        (errors(ours), errors(theirs), int(ours[unit]["reference_length"]))
        for ours, theirs in zip(baseline.utterances, candidate.utterances, strict=True)
    ]
    totals, strata = cluster_totals(baseline.utterances, table)
    if len(totals) < MIN_CLUSTERS:
        raise ComparisonError(
            f"Only {len(totals)} independent groups; at least {MIN_CLUSTERS} are needed "
            "for a bootstrap interval"
        )
    base_errors, cand_errors, length = (int(v) for v in totals.sum(axis=0))
    if base_errors == 0:
        raise ComparisonError("The baseline has no errors; a relative change is undefined")

    draws = resample(totals, strata, replicates, np.random.default_rng(seed)).astype(np.float64)
    base_rates, cand_rates = draws[:, 0] / draws[:, 2], draws[:, 1] / draws[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = cand_rates / base_rates - 1
    difference = bootstrap_interval((cand_errors - base_errors) / length, cand_rates - base_rates)
    if difference.high < 0:
        conclusion = BETTER
    elif difference.low > 0:
        conclusion = WORSE
    else:
        conclusion = INCONCLUSIVE
    return ErrorRateComparison(
        baseline=bootstrap_interval(base_errors / length, base_rates),
        candidate=bootstrap_interval(cand_errors / length, cand_rates),
        difference=difference,
        relative_change=bootstrap_interval(cand_errors / base_errors - 1, relative),
        conclusion=conclusion,
        clusters=len(totals),
        strata=int(strata.max()) + 1,
    )


def block_sensitivity(baseline: Run, candidate: Run) -> dict[int, ErrorRateComparison]:
    """Repeat the WER comparison with other block lengths, if the runs have a reading order.

    The point estimates are the same; only the intervals change. If the conclusion changes too,
    it depends on an arbitrary choice and is not robust. Long blocks leave few of them per
    speaker, which makes a stratified interval slightly too narrow (by about 7% for 7 blocks),
    so they are no proof of precision.

    Returns:
        A comparison per block length; empty for data without a reading order (FLEURS).
    """
    check_comparable(baseline, candidate)
    if any(u.get("position") is None for u in baseline.utterances):
        return {}

    def regroup(run: Run, size: int) -> Run:
        utterances = [{**u, "sample_id": int(u["position"]) // size} for u in run.utterances]
        return Run(run.summary, utterances)

    return {
        size: compare_error_rates(regroup(baseline, size), regroup(candidate, size))
        for size in SENSITIVITY_BLOCKS
    }


def group_error_rates(
    baseline: Run, candidate: Run, labels: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """WER of both runs per group of utterances (for example per speaker). Descriptive only."""
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for ours, theirs, label in zip(baseline.utterances, candidate.utterances, labels, strict=True):
        entry = sums[label]
        entry[0] += 1
        entry[1] += ours["words"]["reference_length"]
        for column, utterance in ((2, ours), (3, theirs)):
            counts = utterance["words"]
            entry[column] += counts["substitutions"] + counts["deletions"] + counts["insertions"]
    return {
        label: {
            "utterances": count,
            "reference_words": words,
            "baseline_wer": base / words,
            "candidate_wer": cand / words,
        }
        for label, (count, words, base, cand) in sorted(sums.items())
    }
