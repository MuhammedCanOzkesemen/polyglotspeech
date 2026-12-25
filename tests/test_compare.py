from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.engines import ENGINE_FILES, TRANSFORMERS
from polyglotspeech.eval import compare
from polyglotspeech.eval.compare import ComparisonError, Run, compare_error_rates
from tests.fakes import recorded_settings

WORDS = 10
RESULTS = Path(__file__).resolve().parents[1] / "results" / "baseline-validation-36d303948781"


def make_run(
    errors: list[int], clusters: list[int], speakers: list[str] | None = None, **config: Any
) -> Run:
    """A run with ``errors[i]`` substitutions in 10 reference words per utterance."""
    settings = dict.fromkeys(compare._MUST_MATCH) | {"batch_size": 16} | config
    environment = {
        "python": "3.13",
        "platform": "Linux",
        "device": "cuda",
        "device_name": "T4",
        "packages": {"torch": "2.11"},
    }
    counts = [
        {
            "substitutions": e,
            "deletions": 0,
            "insertions": 0,
            "reference_length": WORDS,
        }
        for e in errors
    ]
    utterances = [
        {
            "row_index": i,
            "sample_id": cluster,
            "speaker_id": speakers[i] if speakers else None,
            "reference_normalized": f"sentence {cluster}",
            "words": count,
            "chars": count,
        }
        for i, (cluster, count) in enumerate(zip(clusters, counts, strict=True))
    ]
    return Run({"config": settings, "environment": environment}, utterances)


def _singletons(count: int) -> list[int]:
    return list(range(count))


def test_a_consistent_improvement_is_better_and_a_reversed_comparison_worse() -> None:
    clusters = _singletons(40)
    baseline = make_run([3, 4] * 20, clusters)
    candidate = make_run([2, 3] * 20, clusters)

    result = compare_error_rates(baseline, candidate)

    assert result.conclusion == compare.BETTER
    # Every utterance improves by one word: the paired difference has no variance at all.
    assert result.difference.estimate == pytest.approx(-0.1)
    assert (result.difference.low, result.difference.high) == pytest.approx((-0.1, -0.1))
    assert result.baseline.estimate == pytest.approx(0.35)
    assert result.relative_change.estimate == pytest.approx(25 / 35 - 1)
    assert compare_error_rates(candidate, baseline).conclusion == compare.WORSE


def test_identical_and_noisy_runs_are_inconclusive() -> None:
    clusters = _singletons(40)
    baseline = make_run([2, 3] * 20, clusters)
    noisy = make_run([3, 2] * 20, clusters)

    assert compare_error_rates(baseline, baseline).conclusion == compare.INCONCLUSIVE
    result = compare_error_rates(baseline, noisy)
    assert result.conclusion == compare.INCONCLUSIVE
    assert result.difference.low < 0 < result.difference.high


def test_intervals_match_the_cluster_robust_standard_error() -> None:
    """The bootstrap agrees with the analytic (linearised) error of a ratio estimator."""
    rng = np.random.default_rng(1)
    clusters = [int(c) for c in np.repeat(np.arange(150), 3)]
    hardness = np.repeat(rng.integers(0, 5, size=150), 3)
    errors = [int(e) for e in hardness + rng.integers(0, 2, size=450)]
    run = make_run(errors, clusters)

    interval = compare_error_rates(run, run).baseline

    totals = np.array(errors).reshape(150, 3).sum(axis=1)
    standard_error = np.sqrt(((totals - totals.mean()) ** 2).sum()) / (450 * WORDS)
    assert (interval.high - interval.low) / 2 == pytest.approx(1.96 * standard_error, rel=0.05)
    # Treating the recordings as independent would claim far more precision.
    utterances = make_run(errors, _singletons(450))
    independent = compare_error_rates(utterances, utterances).baseline
    assert (interval.high - interval.low) > 1.4 * (independent.high - independent.low)


def test_groups_are_drawn_within_each_speaker() -> None:
    # Speakers differ a lot but are perfectly consistent, so stratified draws never vary.
    speakers = ["a"] * 20 + ["b"] * 20
    run = make_run([1] * 20 + [9] * 20, _singletons(40), speakers)

    result = compare_error_rates(run, run)

    assert (result.clusters, result.strata) == (40, 2)
    assert (result.baseline.low, result.baseline.high) == pytest.approx((0.5, 0.5))


def test_the_result_is_reproducible() -> None:
    baseline = make_run([2, 3, 5, 1] * 10, _singletons(40))
    candidate = make_run([3, 2, 4, 1] * 10, _singletons(40))
    assert compare_error_rates(baseline, candidate) == compare_error_rates(baseline, candidate)


@pytest.mark.parametrize("key", compare._MUST_MATCH)
def test_runs_with_different_settings_are_not_compared(key: str) -> None:
    clusters = _singletons(40)
    baseline = make_run([1] * 40, clusters)
    candidate = make_run([1] * 40, clusters)
    candidate.summary["config"][key] = "other"
    with pytest.raises(ComparisonError, match=f"differ in {key}"):
        compare_error_rates(baseline, candidate)


def test_runs_with_different_utterances_are_not_compared() -> None:
    with pytest.raises(ComparisonError, match="same utterances"):
        compare_error_rates(make_run([1] * 40, _singletons(40)), make_run([1] * 40, [0] * 40))


def test_an_adapter_is_only_compared_with_its_own_base_model() -> None:
    clusters = _singletons(40)
    baseline = make_run([1] * 40, clusters, model={"repo_id": "m", "revision": "a"})
    candidate = make_run([1] * 40, clusters, model={"repo_id": "m", "revision": "b"})
    # Two different models without an adapter are a legitimate comparison.
    assert compare_error_rates(baseline, candidate).conclusion == compare.INCONCLUSIVE
    candidate.summary["config"]["adapter"] = {"repo_id": "x", "revision": "c"}
    with pytest.raises(ComparisonError, match="differ in the base model"):
        compare_error_rates(baseline, candidate)


def test_runs_with_different_speakers_are_not_compared() -> None:
    clusters = _singletons(40)
    baseline = make_run([1] * 40, clusters, speakers=["a"] * 40)
    candidate = make_run([1] * 40, clusters, speakers=["a"] * 39 + ["b"])
    with pytest.raises(ComparisonError, match="speaker_id differs"):
        compare_error_rates(baseline, candidate)


def test_block_sensitivity_changes_the_intervals_only() -> None:
    # Errors come in runs of 20 segments: short blocks miss that dependence.
    pattern = ([1] * 20 + [5] * 20) * 10
    baseline = make_run(pattern, [i // 10 for i in range(400)], speakers=["a"] * 400)
    candidate = make_run([1] * 400, [i // 10 for i in range(400)], speakers=["a"] * 400)
    for run in (baseline, candidate):
        for utterance in run.utterances:
            utterance["position"] = utterance["row_index"]

    main = compare_error_rates(baseline, candidate)
    result = compare.block_sensitivity(baseline, candidate)

    assert {size: r.clusters for size, r in result.items()} == {5: 80, 20: 20}
    assert all(r.difference.estimate == main.difference.estimate for r in result.values())
    widths = [r.difference.high - r.difference.low for r in (result[5], main, result[20])]
    assert widths == sorted(widths)
    assert widths[2] > 1.5 * widths[0]


def test_block_sensitivity_needs_a_reading_order() -> None:
    run = make_run([1] * 40, _singletons(40))
    assert compare.block_sensitivity(run, run) == {}


def test_too_few_groups_and_an_error_free_baseline_are_refused() -> None:
    few = make_run([1] * 40, [i // 4 for i in range(40)])
    with pytest.raises(ComparisonError, match="Only 10 independent groups"):
        compare_error_rates(few, few)
    perfect = make_run([0] * 40, _singletons(40))
    with pytest.raises(ComparisonError, match="no errors"):
        compare_error_rates(perfect, perfect)


def test_environment_differences_are_listed() -> None:
    baseline = make_run([1], [0])
    candidate = make_run([1], [0], batch_size=8)
    candidate.summary["environment"] = {
        **candidate.summary["environment"],
        "packages": {"torch": "2.12"},
    }
    assert compare.environment_differences(baseline, baseline) == {}
    assert compare.environment_differences(baseline, candidate) == {
        "batch_size": [16, 8],
        "package torch": ["2.11", "2.12"],
    }


def test_group_error_rates_use_corpus_totals() -> None:
    baseline, candidate = make_run([2, 4, 6], [0, 1, 2]), make_run([1, 1, 6], [0, 1, 2])
    groups = compare.group_error_rates(baseline, candidate, ["x", "x", "y"])
    assert groups["x"] == {
        "utterances": 2,
        "reference_words": 20,
        "baseline_wer": pytest.approx(0.3),
        "candidate_wer": pytest.approx(0.1),
    }
    assert groups["y"]["candidate_wer"] == pytest.approx(0.6)


def test_stored_baseline_run_loads_and_reproduces_its_wer() -> None:
    run = compare.load_run(RESULTS / "pl")
    result = compare_error_rates(run, run)
    assert result.baseline.estimate == pytest.approx(run.summary["metrics"]["wer"])
    assert (result.clusters, result.strata) == (143, 1)


def test_unreadable_runs_are_reported(tmp_path: Path) -> None:
    with pytest.raises(ComparisonError, match="not a readable evaluation run"):
        compare.load_run(tmp_path)


def test_two_models_may_handle_long_audio_differently_but_not_search_differently() -> None:
    def run(model: str, long_form: str, beams: int = 1) -> Run:
        decoding = {"num_beams": beams, "max_new_tokens": 440, "long_form": long_form}
        return make_run([1, 2] * 15, _singletons(30), model=model, decoding=decoding)

    compare.check_comparable(run("a", "sequential"), run("b", "chunks"))
    with pytest.raises(ComparisonError, match="decoding"):
        compare.check_comparable(run("a", "sequential"), run("a", "chunks"))
    with pytest.raises(ComparisonError, match="decoding"):
        compare.check_comparable(run("a", "sequential"), run("b", "chunks", beams=5))


def test_a_different_precision_is_listed_and_older_runs_count_as_their_device_default() -> None:
    older, fp16, fp32 = (
        make_run([1], [0]),
        make_run([1], [0], precision="fp16"),
        make_run([1], [0], precision="fp32"),
    )
    assert compare.environment_differences(older, fp16) == {}
    assert compare.environment_differences(fp16, fp32) == {"precision": ["fp16", "fp32"]}


def _with_audio_lengths(long_form: Sequence[bool | None], **config: Any) -> Run:
    run = make_run([1, 2] * 15, _singletons(30), **config)
    for utterance, value in zip(run.utterances, long_form, strict=True):
        if value is not None:
            utterance["long_form"] = value
    return run


ENGINE_PAIRS = [
    (engine, name)
    for engine, files in ENGINE_FILES.items()
    for name, spec in cli.MODELS.items()
    if spec in files
]


@pytest.mark.parametrize(("engine", "name"), ENGINE_PAIRS)
def test_every_engine_is_comparable_with_transformers_on_short_audio(
    engine: str, name: str
) -> None:
    """Experiment C3 stopped here: Bitig's CTranslate2 files are in the original repository."""
    short = [False] * 30
    baseline = _with_audio_lengths(short, **recorded_settings(TRANSFORMERS, name))
    candidate = _with_audio_lengths(short, **recorded_settings(engine, name))

    compare.check_comparable(baseline, candidate)
    assert set(compare.environment_differences(baseline, candidate)) == {"engine"}


@pytest.mark.parametrize("evidence", [True, None], ids=["one long recording", "length unknown"])
@pytest.mark.parametrize("side", [0, 1])
def test_the_same_model_must_handle_long_audio_the_same_way_if_there_is_any(
    evidence: bool | None, side: int
) -> None:
    lengths: list[list[bool | None]] = [[False] * 30, [False] * 30]
    lengths[side][7] = evidence
    runs = [
        _with_audio_lengths(values, model="a", decoding={"num_beams": 1, "long_form": way})
        for values, way in zip(lengths, ("sequential", "not supported"), strict=True)
    ]
    with pytest.raises(ComparisonError, match="differ in decoding"):
        compare.check_comparable(*runs)


@pytest.mark.parametrize("change", [{"num_beams": 5}, {"max_new_tokens": 100}])
def test_short_audio_excuses_no_other_decoding_setting(change: dict[str, int]) -> None:
    decoding = {"num_beams": 1, "max_new_tokens": 440, "long_form": "sequential"}
    short = [False] * 30
    baseline = _with_audio_lengths(short, model="a", decoding=decoding)
    candidate = _with_audio_lengths(short, model="a", decoding=decoding | change)
    with pytest.raises(ComparisonError, match="differ in decoding"):
        compare.check_comparable(baseline, candidate)


def test_a_different_handling_of_long_audio_is_reported_with_its_reach() -> None:
    def run(way: str, long_recordings: int) -> Run:
        lengths: list[bool | None] = [i < long_recordings for i in range(30)]
        return _with_audio_lengths(lengths, decoding={"num_beams": 1, "long_form": way})

    assert compare.long_audio_difference(run("a", 1), run("a", 1)) is None
    for recordings in (0, 2):
        assert compare.long_audio_difference(run("a", recordings), run("b", recordings)) == {
            "long_form": ["a", "b"],
            "recordings": recordings,
        }
