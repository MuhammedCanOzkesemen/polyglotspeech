from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path

import pytest

from polyglotspeech.asr.whisper import BASELINE_MODEL, DecodingConfig
from polyglotspeech.data import FLEURS_REVISION, Split, iter_samples
from polyglotspeech.eval.metrics import ErrorCounts
from polyglotspeech.eval.run import (
    SUMMARY_FILE,
    UTTERANCES_FILE,
    RunConfig,
    environment_info,
    evaluate,
    installed_commit,
    summarize,
    write_run,
)
from polyglotspeech.languages import Language
from polyglotspeech.text import NORMALIZER_VERSION
from tests.conftest import FleursParquetFactory
from tests.fakes import ScriptedTranscriber

PL = Language.POLISH

# The synthetic file's references are "Sentence number {i}." for i = 0, 1, 2.
_HYPOTHESES = ["sentence number 0", "Sentence, number one!", ""]


@pytest.fixture
def samples_path(make_fleurs_parquet: FleursParquetFactory) -> Path:
    return make_fleurs_parquet(durations=(1.0, 2.0, 3.0))


def test_evaluate_scores_each_utterance(samples_path: Path) -> None:
    transcriber = ScriptedTranscriber(_HYPOTHESES)

    results = list(evaluate(transcriber, iter_samples(samples_path, PL), PL, batch_size=2))

    assert transcriber.batches == [(2, PL), (1, PL)]
    assert [r.sample_id for r in results] == [1000, 1001, 1002]
    assert [r.row_index for r in results] == [0, 1, 2]
    assert results[0].reference == "Sentence number 0."
    assert results[0].reference_normalized == "sentence number 0"
    assert results[0].words == ErrorCounts(hits=3)
    assert results[1].hypothesis_normalized == "sentence number one"
    assert results[1].words == ErrorCounts(hits=2, substitutions=1)
    assert results[2].words == ErrorCounts(deletions=3)
    assert results[2].duration_seconds == pytest.approx(3.0)


def test_evaluate_rejects_a_transcriber_that_drops_utterances(samples_path: Path) -> None:
    transcriber = ScriptedTranscriber(["only one"])
    with pytest.raises(RuntimeError, match="returned 1 texts for 3 utterances"):
        list(evaluate(transcriber, iter_samples(samples_path, PL), PL, batch_size=3))


def test_evaluate_rejects_invalid_batch_size(samples_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        list(evaluate(ScriptedTranscriber([]), iter_samples(samples_path, PL), PL, batch_size=0))


def test_summary_uses_corpus_totals(samples_path: Path) -> None:
    results = list(
        evaluate(ScriptedTranscriber(_HYPOTHESES), iter_samples(samples_path, PL), PL, 8)
    )

    summary = summarize(results)

    assert summary["num_utterances"] == 3
    assert summary["audio_hours"] == pytest.approx(6.0 / 3600)
    assert summary["words"] == {
        "hits": 5,
        "substitutions": 1,
        "deletions": 3,
        "insertions": 0,
        "reference_length": 9,
    }
    assert summary["wer"] == pytest.approx(4 / 9)
    assert summary["empty_hypotheses"] == 1
    assert summary["long_form_utterances"] == 0


def test_summary_of_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty run"):
        summarize([])


def _config() -> RunConfig:
    return RunConfig(
        language=PL,
        split=Split.VALIDATION,
        model=BASELINE_MODEL,
        decoding=DecodingConfig(),
        batch_size=8,
        limit=None,
        dataset_revision=FLEURS_REVISION,
        normalizer_version=NORMALIZER_VERSION,
    )


def test_write_run_stores_summary_and_utterances(samples_path: Path, tmp_path: Path) -> None:
    results = list(
        evaluate(ScriptedTranscriber(_HYPOTHESES), iter_samples(samples_path, PL), PL, 8)
    )
    output_dir = tmp_path / "run"

    summary_path = write_run(output_dir, _config(), {"device": "cpu"}, results, 1.5)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_path == output_dir / SUMMARY_FILE
    assert summary["config"]["model"]["revision"] == BASELINE_MODEL.revision
    assert summary["config"]["dataset"]["revision"] == FLEURS_REVISION
    assert summary["config"]["split"] == "validation"
    assert summary["config"]["decoding"] == {
        "num_beams": 1,
        "max_new_tokens": 440,
        "long_form": "sequential",
    }
    assert summary["metrics"]["long_form_utterances"] == 0
    assert summary["config"]["normalizer_version"] == NORMALIZER_VERSION
    assert summary["environment"] == {"device": "cpu"}
    assert summary["elapsed_seconds"] == 1.5
    assert summary["metrics"]["wer"] == pytest.approx(4 / 9)

    lines = (output_dir / UTTERANCES_FILE).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["row_index"] for r in records] == [0, 1, 2]
    assert [r["sample_id"] for r in records] == [1000, 1001, 1002]
    assert records[1]["words"]["substitutions"] == 1
    assert records[1]["words"]["reference_length"] == 3


def test_recordings_of_the_same_sentence_stay_separate(
    make_fleurs_parquet: FleursParquetFactory, tmp_path: Path
) -> None:
    path = make_fleurs_parquet(durations=(1.0, 1.0), row_overrides={1: {"id": 1000}})
    results = list(
        evaluate(ScriptedTranscriber(["a", "b"]), iter_samples(path, PL), PL, batch_size=2)
    )

    write_run(tmp_path / "run", _config(), {}, results, 0.0)

    lines = (tmp_path / "run" / UTTERANCES_FILE).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [(r["row_index"], r["sample_id"], r["hypothesis"]) for r in records] == [
        (0, 1000, "a"),
        (1, 1000, "b"),
    ]


def test_write_run_rejects_duplicate_row_indices(samples_path: Path, tmp_path: Path) -> None:
    results = list(
        evaluate(ScriptedTranscriber(_HYPOTHESES), iter_samples(samples_path, PL), PL, 8)
    )
    duplicated = [results[0], results[1], results[0]]

    with pytest.raises(ValueError, match="same row_index"):
        write_run(tmp_path / "run", _config(), {}, duplicated, 0.0)
    assert not (tmp_path / "run").exists()


def test_long_recordings_are_scored_and_flagged(
    make_fleurs_parquet: FleursParquetFactory, tmp_path: Path
) -> None:
    # Regression: a 31.74 s recording stopped the English validation run in version 1.
    path = make_fleurs_parquet(durations=(2.0, 31.74))
    results = list(
        evaluate(
            ScriptedTranscriber(["sentence number 0", "sentence number 1"]),
            iter_samples(path, PL),
            PL,
            batch_size=2,
        )
    )

    assert [r.long_form for r in results] == [False, True]
    assert results[1].duration_seconds == pytest.approx(31.74)
    assert results[1].words == ErrorCounts(hits=3)
    assert summarize(results)["long_form_utterances"] == 1


def test_write_run_leaves_no_partial_directory(samples_path: Path, tmp_path: Path) -> None:
    results = list(
        evaluate(ScriptedTranscriber(_HYPOTHESES), iter_samples(samples_path, PL), PL, 8)
    )
    runs = tmp_path / "runs"
    leftover = runs / ".run.partial"
    leftover.mkdir(parents=True)
    (leftover / UTTERANCES_FILE).write_text("interrupted", encoding="utf-8")
    (runs / "run").mkdir()  # an empty output directory is allowed

    write_run(runs / "run", _config(), {}, results, 0.0)

    assert sorted(p.name for p in runs.iterdir()) == ["run"]
    assert sorted(p.name for p in (runs / "run").iterdir()) == [SUMMARY_FILE, UTTERANCES_FILE]


def test_write_run_writes_nothing_for_an_empty_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty run"):
        write_run(tmp_path / "run", _config(), {}, [], 0.0)
    assert list(tmp_path.iterdir()) == []


def test_write_run_refuses_to_overwrite(tmp_path: Path) -> None:
    (tmp_path / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already contains a run"):
        write_run(tmp_path, _config(), {}, [], 0.0)


def test_environment_info_reports_versions() -> None:
    info = environment_info("cuda", "Tesla T4")

    assert info["device"] == "cuda"
    assert info["device_name"] == "Tesla T4"
    assert info["packages"]["jiwer"] is not None
    assert set(info["packages"]) >= {"polyglotspeech", "torch", "transformers"}
    # Installed from the working tree in tests, not from a Git URL.
    assert info["installed_commit"] is None


class _FakeDistribution:
    def __init__(self, direct_url: str | None) -> None:
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        assert filename == "direct_url.json"
        return self._direct_url


@pytest.mark.parametrize(
    ("direct_url", "expected"),
    [
        (
            '{"url": "https://github.com/o/r", "vcs_info": {"vcs": "git", '
            '"requested_revision": "abc", "commit_id": "' + "a" * 40 + '"}}',
            "a" * 40,
        ),
        ('{"url": "file:///src", "dir_info": {"editable": true}}', None),
        (None, None),
    ],
)
def test_installed_commit_reads_pips_direct_url_record(
    monkeypatch: pytest.MonkeyPatch, direct_url: str | None, expected: str | None
) -> None:
    monkeypatch.setattr(metadata, "distribution", lambda name: _FakeDistribution(direct_url))
    assert installed_commit() == expected


def test_installed_commit_without_the_package(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    assert installed_commit() is None
