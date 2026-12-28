from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from polyglotspeech import cli
from polyglotspeech.asr.engines import CTranslate2Transcriber
from polyglotspeech.asr.whisper import WHISPER_MODELS, AdapterSpec, ModelSpec
from polyglotspeech.data import (
    MLS_REPO_ID,
    MLS_REVISION,
    AcousticLibrary,
    ConversationSample,
    MlsSample,
    Split,
)
from polyglotspeech.eval import compare
from polyglotspeech.eval import run as eval_run
from polyglotspeech.languages import Language
from polyglotspeech.pipeline import Segment, SileroDetector, SpeechSettings
from polyglotspeech.pipeline.speech import DEFAULT_SETTINGS
from tests.conftest import FleursParquetFactory
from tests.fakes import ScriptedTranscriber


@pytest.fixture
def offline_split(
    monkeypatch: pytest.MonkeyPatch, make_fleurs_parquet: FleursParquetFactory
) -> list[tuple[Language, Split]]:
    """Replace the network download with a local synthetic file; record requested splits."""
    path = make_fleurs_parquet(durations=(1.0, 2.0, 3.0))
    requested: list[tuple[Language, Split]] = []

    def fake_download(language: Language, split: Split) -> Path:
        requested.append((language, split))
        return path

    monkeypatch.setattr(cli, "download_split", fake_download)
    return requested


def test_data_info_prints_statistics(
    offline_split: list[tuple[Language, Split]], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli.main(["data", "info", "--lang", "pl", "--split", "validation"])

    output = capsys.readouterr().out
    assert exit_code == cli.EXIT_OK
    assert offline_split == [(Language.POLISH, Split.VALIDATION)]
    assert "pl_pl / validation" in output
    assert "utterances : 3" in output
    assert "decoded" not in output


def test_data_info_decodes_when_requested(
    offline_split: list[tuple[Language, Split]], capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli.main(["data", "info", "--lang", "tr", "--split", "test", "--decode", "2"])

    assert exit_code == cli.EXIT_OK
    assert "decoded    : 2 utterances, 3.0 s" in capsys.readouterr().out


def test_data_info_reports_format_errors(
    monkeypatch: pytest.MonkeyPatch,
    make_fleurs_parquet: FleursParquetFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = make_fleurs_parquet(drop_columns=("audio",))
    monkeypatch.setattr(cli, "download_split", lambda language, split: broken)

    exit_code = cli.main(["data", "info", "--lang", "en", "--split", "test"])

    assert exit_code == cli.EXIT_DATA_ERROR
    assert "missing columns: audio" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["data", "info", "--lang", "de", "--split", "test"],
        ["data", "info", "--lang", "pl", "--split", "dev"],
        ["data", "info", "--lang", "pl", "--split", "test", "--decode", "0"],
        ["data", "info", "--lang", "pl"],
        [],
    ],
)
def test_invalid_arguments_exit_with_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)
    assert raised.value.code == 2


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(["--version"])
    assert raised.value.code == 0
    assert "polyglotspeech 0.1.0" in capsys.readouterr().out


@pytest.fixture
def fake_transcriber(monkeypatch: pytest.MonkeyPatch) -> ScriptedTranscriber:
    transcriber = ScriptedTranscriber(["sentence number 0", "sentence number one", "x"])
    monkeypatch.setattr(cli, "_load_transcriber", lambda *options: transcriber)
    return transcriber


def test_eval_writes_a_run(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "pl"

    exit_code = cli.main(
        ["eval", "--lang", "pl", "--split", "validation", "--output-dir", str(output_dir)]
    )

    assert exit_code == cli.EXIT_OK
    assert offline_split == [(Language.POLISH, Split.VALIDATION)]
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["num_utterances"] == 3
    assert summary["environment"]["device"] == "cpu"
    assert summary["environment"]["device_name"] is None
    # 1 substitution + 3 deletions over 9 reference words
    assert "Polish / validation: 3 utterances, WER 44.44%" in capsys.readouterr().out


def test_eval_respects_limit_and_batch_size(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    tmp_path: Path,
) -> None:
    argv = ["eval", "--lang", "pl", "--split", "validation", "--output-dir", str(tmp_path / "r")]
    exit_code = cli.main([*argv, "--limit", "2", "--batch-size", "1"])

    assert exit_code == cli.EXIT_OK
    assert fake_transcriber.batches == [(1, Language.POLISH), (1, Language.POLISH)]


def test_eval_refuses_the_test_split_without_final_flag(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = cli.main(
        ["eval", "--lang", "tr", "--split", "test", "--output-dir", str(tmp_path / "r")]
    )

    assert exit_code == cli.EXIT_USAGE_ERROR
    assert "reserved for final evaluation" in capsys.readouterr().err
    assert offline_split == []  # nothing was downloaded
    assert fake_transcriber.batches == []


def test_eval_on_the_test_split_with_final_flag(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    tmp_path: Path,
) -> None:
    argv = ["eval", "--lang", "tr", "--split", "test", "--output-dir", str(tmp_path / "r")]
    assert cli.main([*argv, "--final-test"]) == cli.EXIT_OK
    assert offline_split == [(Language.TURKISH, Split.TEST)]


def test_eval_refuses_to_overwrite_a_run_before_loading_the_model(
    offline_split: list[tuple[Language, Split]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")

    def must_not_load(*options: object) -> None:
        raise AssertionError("model loaded")

    monkeypatch.setattr(cli, "_load_transcriber", must_not_load)

    argv = ["eval", "--lang", "pl", "--split", "validation", "--output-dir", str(tmp_path)]
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR
    assert "already contains a run" in capsys.readouterr().err


def test_device_name_is_only_queried_for_cuda() -> None:
    assert cli._device_name("cpu") is None


_COMMIT = "6da00c2368d0ec9cb857b814bd3de261ebda7963"


def _eval_argv(tmp_path: Path) -> list[str]:
    return ["eval", "--lang", "en", "--split", "validation", "--output-dir", str(tmp_path / "r")]


def test_eval_records_the_adapter(
    offline_split: list[tuple[Language, Split]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[object] = []

    def load(
        device: object, adapter: object, model: object, precision: object, engine: object
    ) -> ScriptedTranscriber:
        loaded.append(adapter)
        return ScriptedTranscriber(["a", "b", "c"])

    monkeypatch.setattr(cli, "_load_transcriber", load)

    assert cli.main([*_eval_argv(tmp_path), "--adapter", f"owner/repo@{_COMMIT}"]) == cli.EXIT_OK

    assert loaded == [AdapterSpec("owner/repo", _COMMIT)]
    config = json.loads((tmp_path / "r" / "summary.json").read_text(encoding="utf-8"))["config"]
    assert config["adapter"] == {
        "repo_id": "owner/repo",
        "revision": _COMMIT,
        "path": "adapter",
        "scale": 1.0,
    }


def test_eval_of_a_scaled_checkpoint(
    offline_split: list[tuple[Language, Split]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[object] = []

    def load(
        device: object, adapter: object, model: object, precision: object, engine: object
    ) -> ScriptedTranscriber:
        loaded.append(adapter)
        return ScriptedTranscriber(["a", "b", "c"])

    monkeypatch.setattr(cli, "_load_transcriber", load)
    options = ["--adapter-path", "checkpoints/checkpoint-50", "--adapter-scale", "0.25"]
    argv = [*_eval_argv(tmp_path), "--adapter", f"owner/repo@{_COMMIT}", *options]

    assert cli.main(argv) == cli.EXIT_OK
    assert loaded == [AdapterSpec("owner/repo", _COMMIT, "checkpoints/checkpoint-50", 0.25)]


@pytest.mark.parametrize(
    "options",
    [
        ["--adapter-scale", "0.5"],  # without --adapter it would be ignored
        ["--adapter", f"owner/repo@{_COMMIT}", "--adapter-scale", "0"],
        ["--adapter", f"owner/repo@{_COMMIT}", "--adapter-scale", "1.5"],
        ["--adapter", f"owner/repo@{_COMMIT}", "--adapter-path", "../other"],
    ],
)
def test_invalid_adapter_options_are_refused(tmp_path: Path, options: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main([*_eval_argv(tmp_path), *options])
    assert raised.value.code == 2


@pytest.mark.parametrize("value", ["owner/repo", "owner/repo@main", f"repo@{_COMMIT}"])
def test_the_adapter_must_be_pinned(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main([*_eval_argv(tmp_path), "--adapter", value])
    assert raised.value.code == 2


def test_eval_on_mls(
    fake_transcriber: ScriptedTranscriber, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    samples = [
        MlsSample(4, i, "7", np.zeros(16_000, dtype=np.float32), f"zdanie {i}", 40 + i)
        for i in range(3)
    ]
    monkeypatch.setattr(cli, "download_mls_dev", lambda: Path("dev.parquet"))
    monkeypatch.setattr(cli, "iter_mls_samples", lambda path, limit: iter(samples))
    argv = ["eval", "--lang", "pl", "--split", "validation", "--dataset", "mls"]

    assert cli.main([*argv, "--output-dir", str(tmp_path / "r")]) == cli.EXIT_OK

    config = json.loads((tmp_path / "r" / "summary.json").read_text(encoding="utf-8"))["config"]
    assert config["dataset"] == {"repo_id": MLS_REPO_ID, "revision": MLS_REVISION}
    lines = (tmp_path / "r" / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
    assert {(json.loads(x)["speaker_id"], json.loads(x)["sample_id"]) for x in lines} == {("7", 4)}
    assert [json.loads(x)["position"] for x in lines] == [40, 41, 42]


def test_eval_with_babble_on_another_model(
    monkeypatch: pytest.MonkeyPatch, make_fleurs_parquet: FleursParquetFactory, tmp_path: Path
) -> None:
    split = make_fleurs_parquet(durations=(1.0,) * 8)
    monkeypatch.setattr(cli, "download_split", lambda language, split_name: split)
    loaded: list[object] = []

    def load(
        device: object, adapter: object, model: object, precision: object, engine: object
    ) -> ScriptedTranscriber:
        loaded.append(model)
        return ScriptedTranscriber(["a", "b"])

    monkeypatch.setattr(cli, "_load_transcriber", load)
    options = ["--model", "medium", "--babble-snr", "5", "--limit", "2"]

    assert cli.main([*_eval_argv(tmp_path), *options]) == cli.EXIT_OK

    assert loaded == [WHISPER_MODELS["medium"]]
    summary = json.loads((tmp_path / "r" / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["babble_snr_db"] == 5
    assert summary["metrics"]["num_utterances"] == 2


@pytest.mark.parametrize(
    "options", [["--split", "test"], ["--split", "validation", "--dataset", "mls"]]
)
def test_babble_is_limited_to_fleurs_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    argv = ["eval", "--lang", "pl", *options, "--final-test", "--babble-snr", "5"]
    assert cli.main([*argv, "--output-dir", str(tmp_path / "r")]) == cli.EXIT_USAGE_ERROR
    assert "supports only FLEURS validation" in capsys.readouterr().err


def test_nonspeech_writes_a_report_for_every_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    transcriber = ScriptedTranscriber(["Thank you."] + [""] * 200)
    monkeypatch.setattr(cli, "_load_transcriber", lambda *options: transcriber)
    output = tmp_path / "nonspeech.json"
    argv = ["nonspeech", "--model", "large-v3", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    counts = {k: v["clips_with_text"] for k, v in report["languages"].items()}
    assert sum(counts.values()) == 1
    assert set(counts) == {"pl", "en", "tr"}
    assert "text for 1 of 57 clips" in capsys.readouterr().out
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR  # never overwritten


@pytest.mark.parametrize(
    "options", [["--lang", "tr", "--split", "validation"], ["--lang", "pl", "--split", "test"]]
)
def test_mls_is_limited_to_polish_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    # Even --final-test does not give access to an MLS test split.
    argv = ["eval", *options, "--dataset", "mls", "--final-test", "--output-dir"]
    assert cli.main([*argv, str(tmp_path / "r")]) == cli.EXIT_USAGE_ERROR
    assert "supports only --lang pl --split validation" in capsys.readouterr().err


_STORED = Path(__file__).resolve().parents[1] / "results" / "baseline-validation-36d303948781"


def test_compare_writes_a_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "new" / "comparison.json"
    run = str(_STORED / "pl")
    argv = ["compare", "--baseline", run, "--candidate", run, "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["wer"]["conclusion"] == "inconclusive"
    assert report["wer"]["clusters"] == 143
    assert set(report["errors"]) == {"note", "baseline", "candidate", "groups", "changes"}
    assert report["wer_by_block_segments"] == {}  # FLEURS has no reading order
    assert report["conclusion_robust_to_block_length"] is None
    printed = capsys.readouterr().out
    assert "WER 17.27% -> 17.27%, difference +0.00 points" in printed
    assert "note" not in printed
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR  # never overwritten


def _copy_run(target: Path, position: bool = False, torch: str | None = None) -> str:
    """Copy the stored Polish baseline, optionally with a reading order or another PyTorch."""
    target.mkdir()
    summary = json.loads((_STORED / "pl" / "summary.json").read_text(encoding="utf-8"))
    if torch:
        summary["environment"]["packages"]["torch"] = torch
    (target / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    lines = (_STORED / "pl" / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    if position:
        rows = [{**row, "speaker_id": "7", "position": row["row_index"]} for row in rows]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (target / "utterances.jsonl").write_text(text, encoding="utf-8")
    return str(target)


def test_compare_reports_the_block_length_sensitivity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 338 segments make only 17 blocks of 20.
    monkeypatch.setattr(compare, "MIN_CLUSTERS", 10)
    run = _copy_run(tmp_path / "run", position=True)
    output = tmp_path / "c.json"

    argv = ["compare", "--baseline", run, "--candidate", run, "--output", str(output)]
    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    clusters = {k: v["clusters"] for k, v in report["wer_by_block_segments"].items()}
    assert clusters == {"5": 68, "20": 17}
    assert report["conclusion_robust_to_block_length"] is True
    assert "blocks of 20 segments" in capsys.readouterr().out


def test_compare_can_require_the_same_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _copy_run(tmp_path / "run", torch="2.0")
    argv = ["compare", "--baseline", str(_STORED / "pl"), "--candidate", other, "--output"]

    assert cli.main([*argv, str(tmp_path / "a.json")]) == cli.EXIT_OK
    assert "note: the environments differ in package torch" in capsys.readouterr().out
    strict = [*argv, str(tmp_path / "b.json"), "--require-same-environment"]
    assert cli.main(strict) == cli.EXIT_DATA_ERROR
    assert "The environments differ" in capsys.readouterr().err
    assert not (tmp_path / "b.json").exists()


def test_compare_refuses_different_languages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["compare", "--baseline", str(_STORED / "pl"), "--candidate", str(_STORED / "tr")]
    assert cli.main([*argv, "--output", str(tmp_path / "c.json")]) == cli.EXIT_DATA_ERROR
    assert "The runs differ in language" in capsys.readouterr().err
    assert not (tmp_path / "c.json").exists()


def test_bench_uses_validation_audio(
    offline_split: list[tuple[Language, Split]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transcriber = ScriptedTranscriber([""] * 10)
    monkeypatch.setattr(cli, "_load_transcriber", lambda *options: transcriber)
    output = tmp_path / "bench.json"
    argv = ["bench", "--lang", "pl", "--limit", "2", "--repeats", "1", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    assert offline_split == [(Language.POLISH, Split.VALIDATION)]
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["speed"]["utterances"] == 2
    assert report["peak_gpu_memory_gb"] is None
    assert "Real-time factor" in capsys.readouterr().out
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def test_eval_runs_when_the_installed_commit_matches(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(eval_run, "installed_commit", lambda: _COMMIT)

    assert cli.main([*_eval_argv(tmp_path), "--expect-commit", _COMMIT]) == cli.EXIT_OK


@pytest.mark.parametrize("installed", ["0" * 40, None])
def test_eval_refuses_a_different_installed_commit(
    offline_split: list[tuple[Language, Split]],
    fake_transcriber: ScriptedTranscriber,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    installed: str | None,
) -> None:
    # Regression: pip kept an older install of the same version, so a notebook pinned to
    # a new commit ran old code.
    monkeypatch.setattr(eval_run, "installed_commit", lambda: installed)

    exit_code = cli.main([*_eval_argv(tmp_path), "--expect-commit", _COMMIT])

    assert exit_code == cli.EXIT_USAGE_ERROR
    assert f"not {_COMMIT}" in capsys.readouterr().err
    assert offline_split == []  # stopped before any download
    assert fake_transcriber.batches == []
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("value", ["6da00c2", _COMMIT.upper(), _COMMIT + "0", "main"])
def test_expect_commit_requires_a_full_hash(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main([*_eval_argv(tmp_path), "--expect-commit", value])
    assert raised.value.code == 2


_E1_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "e1_lora_pl.toml"


def _train_argv(tmp_path: Path, config: Path = _E1_CONFIG) -> list[str]:
    return ["train", "--config", str(config), "--output-dir", str(tmp_path / "run")]


@pytest.fixture
def recorded_training(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path, int | None]]:
    """Replaces the GPU training run with a recorder."""
    calls: list[tuple[str, Path, int | None]] = []

    def fake_run(config: object, output_dir: Path, stop_after_step: int | None) -> int:
        calls.append((getattr(config, "name", ""), output_dir, stop_after_step))
        return cli.EXIT_OK

    monkeypatch.setattr(cli, "_run_training", fake_run)
    return calls


def test_train_runs_a_valid_config(
    recorded_training: list[tuple[str, Path, int | None]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(eval_run, "installed_commit", lambda: _COMMIT)
    argv = [*_train_argv(tmp_path), "--expect-commit", _COMMIT, "--stop-after-step", "5"]

    assert cli.main(argv) == cli.EXIT_OK
    assert recorded_training == [("e1-lora-pl", tmp_path / "run", 5)]


def test_train_rejects_invalid_and_missing_configs(
    recorded_training: list[tuple[str, Path, int | None]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = tmp_path / "broken.toml"
    broken.write_text(
        _E1_CONFIG.read_text(encoding="utf-8").replace("r = 16", "r = 0"), encoding="utf-8"
    )

    assert cli.main(_train_argv(tmp_path, broken)) == cli.EXIT_USAGE_ERROR
    assert "lora.r must be positive" in capsys.readouterr().err
    assert cli.main(_train_argv(tmp_path, tmp_path / "missing.toml")) == cli.EXIT_USAGE_ERROR
    assert recorded_training == []


def test_train_refuses_a_different_installed_commit(
    recorded_training: list[tuple[str, Path, int | None]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(eval_run, "installed_commit", lambda: "0" * 40)

    exit_code = cli.main([*_train_argv(tmp_path), "--expect-commit", _COMMIT])

    assert exit_code == cli.EXIT_USAGE_ERROR
    assert recorded_training == []


def _must_not_load(*options: object) -> ScriptedTranscriber:
    raise AssertionError("the model must not be loaded")


@pytest.mark.parametrize("command", ["eval", "bench"])
def test_a_language_the_model_does_not_know_is_refused_before_loading(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    output = str(tmp_path / "r")
    options = {
        "eval": ["--split", "validation", "--output-dir", output],
        "bench": ["--output", output],
    }[command]

    argv = [command, "--model", "cohere-transcribe-2", "--lang", "tr", *options]

    assert cli.main(argv) == cli.EXIT_USAGE_ERROR
    assert "cohere-transcribe-2 does not support Turkish" in capsys.readouterr().err


def test_nonspeech_skips_languages_the_model_does_not_know(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcriber = ScriptedTranscriber([""] * 200)
    monkeypatch.setattr(cli, "_load_transcriber", lambda *options: transcriber)
    output = tmp_path / "nonspeech.json"

    argv = ["nonspeech", "--model", "cohere-transcribe-2", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["languages"]) == {"pl", "en"}
    assert report["precision"] == "fp32"


def test_a_whisper_adapter_is_refused_for_another_model_family(tmp_path: Path) -> None:
    options = ["--model", "cohere-transcribe-2", "--adapter", f"owner/repo@{_COMMIT}"]
    with pytest.raises(SystemExit) as raised:
        cli.main([*_eval_argv(tmp_path), *options])
    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("model", "family"),
    [("large-v3", "WhisperTranscriber"), ("cohere-transcribe-2", "CohereTranscriber")],
)
def test_each_model_is_loaded_by_its_family_with_the_chosen_precision(
    model: str,
    family: str,
    offline_split: list[tuple[Language, Split]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loaded: list[tuple[object, object]] = []

    def load(spec: object, **options: object) -> ScriptedTranscriber:
        loaded.append((spec, options["precision"]))
        return ScriptedTranscriber(["a", "b", "c"])

    monkeypatch.setattr(getattr(cli, family), "from_pretrained", load)

    argv = [*_eval_argv(tmp_path), "--model", model, "--precision", "fp32"]

    assert cli.main(argv) == cli.EXIT_OK
    assert loaded == [(cli.MODELS[model], "fp32")]
    config = json.loads((tmp_path / "r" / "summary.json").read_text(encoding="utf-8"))["config"]
    assert config["precision"] == "fp32"


def _memory_argv(tmp_path: Path, *routes: str) -> list[str]:
    options = [part for route in routes for part in ("--route", route)]
    return ["memory", *options, "--limit", "2", "--output", str(tmp_path / "memory.json")]


def test_memory_is_measured_with_all_models_of_the_system_loaded(
    offline_split: list[tuple[Language, Split]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loaded: dict[str, ScriptedTranscriber] = {}
    measurements: list[tuple[int, int]] = []

    def load(
        device: str | None,
        adapter: AdapterSpec | None,
        model: ModelSpec,
        precision: str | None,
        engine: str,
    ) -> ScriptedTranscriber:
        loaded[model.repo_id] = ScriptedTranscriber(["text"] * 10)
        return loaded[model.repo_id]

    def measure(device: str) -> dict[str, float]:
        measurements.append((len(loaded), sum(len(t.batches) for t in loaded.values())))
        return {"peak_allocated": float(len(measurements))}

    monkeypatch.setattr(cli, "_load_transcriber", load)
    monkeypatch.setattr(cli, "_gpu_memory_gb", measure)
    cohere = "cohere-transcribe-2"
    argv = _memory_argv(tmp_path, f"pl={cohere}", f"en={cohere}", "tr=large-v3")

    assert cli.main(argv) == cli.EXIT_OK

    # Two models for three languages: measured after loading and after the last utterance.
    assert measurements == [(2, 0), (2, 6)]
    polish, english = [(1, Language.POLISH)] * 2, [(1, Language.ENGLISH)] * 2
    assert loaded[cli.MODELS[cohere].repo_id].batches == polish + english
    assert loaded[cli.MODELS["large-v3"].repo_id].batches == [(1, Language.TURKISH)] * 2
    report = json.loads((tmp_path / "memory.json").read_text(encoding="utf-8"))
    assert report["route"] == {"pl": cohere, "en": cohere, "tr": "large-v3"}
    assert report["gpu_memory_after_loading_gb"] == {"peak_allocated": 1.0}
    assert report["gpu_memory_gb"] == {"peak_allocated": 2.0}
    assert report["longest_seconds"]["tr"] == pytest.approx(3.0)
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR  # never overwrites a result


@pytest.mark.parametrize("routes", [["tr=cohere-transcribe-2"], ["pl=small", "pl=medium"]])
def test_an_impossible_route_is_refused_before_loading(
    routes: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    assert cli.main(_memory_argv(tmp_path, *routes)) == cli.EXIT_USAGE_ERROR


@pytest.mark.parametrize("route", ["pl=unknown", "pl", "xx=small"])
def test_a_malformed_route_is_refused(route: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(_memory_argv(tmp_path, route))
    assert raised.value.code == 2


def test_gpu_memory_separates_this_process_from_the_whole_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = SimpleNamespace(
        mem_get_info=lambda device: (6e9, 16e9),
        memory_allocated=lambda device: 7e9,
        max_memory_allocated=lambda device: 8e9,
        max_memory_reserved=lambda device: 9e9,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    assert cli._gpu_memory_gb("cuda") == {
        "allocated": 7.0,
        "peak_allocated": 8.0,
        "peak_reserved": 9.0,
        "device_used": 10.0,
        "device_total": 16.0,
    }
    assert cli._gpu_memory_gb("cpu") is None


def test_peak_host_memory_is_in_gigabytes() -> None:
    peak = cli._peak_host_memory_gb()
    # A test process needs far more than 10 MB and far less than 100 GB: this catches a wrong unit.
    assert (peak is None) if sys.platform == "win32" else (peak is not None and 0.01 < peak < 100)


def test_an_engine_without_a_file_of_the_model_is_refused_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    options = ["--model", "cohere-transcribe-2", "--engine", "ctranslate2"]

    assert cli.main([*_eval_argv(tmp_path), *options]) == cli.EXIT_USAGE_ERROR
    assert "no file of cohere-transcribe-2 for ctranslate2" in capsys.readouterr().err
    routes = _memory_argv(tmp_path, "pl=cohere-transcribe-2@ctranslate2")
    assert cli.main(routes) == cli.EXIT_USAGE_ERROR


def test_eval_records_the_engine_and_leaves_out_long_utterances(
    offline_split: list[tuple[Language, Split]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requested: list[tuple[str, ModelSpec]] = []

    def load(engine: str, model: ModelSpec, *_: object) -> ScriptedTranscriber:
        requested.append((engine, model))
        return ScriptedTranscriber(["a", "b", "c"])

    monkeypatch.setattr(cli, "load_engine", load)
    options = ["--model", "large-v3", "--engine", "transcribe.cpp", "--max-seconds", "1"]

    assert cli.main([*_eval_argv(tmp_path), *options]) == cli.EXIT_OK

    assert requested == [("transcribe.cpp", WHISPER_MODELS["large-v3"])]
    summary = json.loads((tmp_path / "r" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["config"]["engine"], summary["config"]["max_seconds"]) == ("transcribe.cpp", 1)
    assert summary["metrics"]["num_utterances"] == 1  # of 1, 2 and 3 seconds


def test_mediaspeech_is_only_for_turkish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    argv = [*_eval_argv(tmp_path), "--dataset", "mediaspeech"]

    assert cli.main(argv) == cli.EXIT_USAGE_ERROR
    assert "mediaspeech supports only --lang tr" in capsys.readouterr().err


class _AllSpeech:
    def __init__(self, settings: SpeechSettings = DEFAULT_SETTINGS) -> None:
        self.settings = settings

    def detect(self, audio: Any) -> list[Segment]:
        return [Segment(0, audio.size)]


@pytest.fixture
def system_models(
    offline_split: list[tuple[Language, Split]], monkeypatch: pytest.MonkeyPatch
) -> dict[tuple[str, str], ScriptedTranscriber]:
    """Fake models for commands that run the whole pipeline."""
    loaded: dict[tuple[str, str], ScriptedTranscriber] = {}

    def load(
        device: object, adapter: object, model: ModelSpec, precision: object, engine: str
    ) -> ScriptedTranscriber:
        transcriber = ScriptedTranscriber(["one two three"] * 100)
        transcriber.confidence = 0.5
        loaded[model.repo_id, engine] = transcriber
        return transcriber

    monkeypatch.setattr(cli, "_load_transcriber", load)
    monkeypatch.setattr(SileroDetector, "load", _AllSpeech)
    return loaded


def test_system_measures_the_waiting_time_per_language(
    system_models: dict[tuple[str, str], ScriptedTranscriber],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "system.json"
    argv = ["system", "--route", "pl=cohere-transcribe-2", "--route", "tr=large-v3@ctranslate2"]
    argv += ["--users", "1", "2", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["route"] == {"pl": "cohere-transcribe-2", "tr": "large-v3@ctranslate2"}
    assert set(report["load_seconds"]) == {*report["route"].values(), "voice detection"}
    assert set(report["first_request_seconds"]) == {"pl", "tr"}
    assert report["recordings"] == {"pl": 3, "tr": 3}
    assert report["waiting_by_users"]["1"]["tr"]["requests"] == 6  # two repeats
    assert report["waiting_by_users"]["2"]["tr"]["requests"] == 3
    # One first request, two repeats of three recordings, and three for two users.
    batches = {engine: t.batches for (_, engine), t in system_models.items()}
    assert batches["ctranslate2"] == [(1, Language.TURKISH)] * 10
    assert "2 users, tr: p50" in capsys.readouterr().out
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR  # never overwrites a result


def test_wrong_language_reports_both_groups(
    system_models: dict[tuple[str, str], ScriptedTranscriber], tmp_path: Path
) -> None:
    output = tmp_path / "wrong.json"
    argv = ["wrong-language", "--route", "pl=large-v3", "--spoken", "tr", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert (report["selected"], report["spoken"]) == ("pl", "tr")
    assert (report["right"]["clips"], report["wrong"]["clips"]) == (3, 3)
    assert report["lower_confidence_share"] == 0.5
    (transcriber,) = system_models.values()
    assert transcriber.batches == [(1, Language.POLISH)] * 6


@pytest.mark.parametrize(
    "routes", [["tr=large-v3"], ["pl=large-v3", "en=large-v3"]], ids=["same language", "two routes"]
)
def test_wrong_language_needs_one_other_language(
    routes: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    options = [part for route in routes for part in ("--route", route)]
    argv = ["wrong-language", *options, "--spoken", "tr", "--output", str(tmp_path / "w.json")]
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def _config(directory: Path) -> dict[str, Any]:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    config: dict[str, Any] = summary["config"]
    return config


def _utterances(directory: Path) -> list[dict[str, Any]]:
    lines = (directory / "utterances.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_eval_writes_one_run_per_condition(
    system_models: dict[tuple[str, str], ScriptedTranscriber],
    acoustics: AcousticLibrary,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(cli, "load_acoustics", lambda: acoustics)
    argv = [*_eval_argv(tmp_path), "--confidence", "--condition", "clean", "room", "noise-5"]

    assert cli.main(argv) == cli.EXIT_OK

    assert len(system_models) == 1  # loaded once for all conditions
    configs = {name: _config(tmp_path / "r" / name) for name in ("clean", "room", "noise-5")}
    # A clean run can be compared with runs from before conditions existed.
    assert [c["condition"] for c in configs.values()] == [None, "room", "noise-5"]
    assert [u["confidence"] for u in _utterances(tmp_path / "r" / "room")] == [0.5] * 3
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


@pytest.mark.parametrize("mode", ["trim", "leveled", "gate", "answers"])
def test_eval_with_voice_detection(
    system_models: dict[tuple[str, str], ScriptedTranscriber], tmp_path: Path, mode: str
) -> None:
    argv = [*_eval_argv(tmp_path), "--voice-detection", "--detection-mode", mode]
    assert cli.main(argv) == cli.EXIT_OK
    config = _config(tmp_path / "r")
    assert (config["voice_detection"], config["detection_mode"]) == (True, mode)


def test_conversations_are_scored_without_hesitations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample = ConversationSample(3, 7, np.zeros(16_000, dtype=np.float32), "UM OKAY YES", "Irish")
    monkeypatch.setattr(cli, "download_conversations", lambda source: [])
    monkeypatch.setattr(cli, "iter_conversation_samples", lambda *options: iter([sample]))
    monkeypatch.setattr(cli, "_load_transcriber", lambda *_: ScriptedTranscriber(["OK, uh, yes."]))
    argv = ["eval", "--lang", "en", "--split", "validation", "--dataset", "edacc"]

    assert cli.main([*argv, "--output-dir", str(tmp_path / "r")]) == cli.EXIT_OK

    (utterance,) = _utterances(tmp_path / "r")
    assert utterance["reference_normalized"] == utterance["hypothesis_normalized"] == "okay yes"
    assert utterance["hypothesis"] == "OK, uh, yes."
    assert (utterance["sample_id"], utterance["group"]) == (7, "Irish")
    assert _config(tmp_path / "r")["word_replacements"]["ok"] == "okay"


@pytest.mark.parametrize(
    "options",
    [
        ["--lang", "en", "--split", "validation", "--dataset", "edacc", "--condition", "room"],
        ["--lang", "pl", "--split", "test", "--final-test", "--condition", "room"],
        ["--lang", "pl", "--split", "validation", "--babble-snr", "5", "--condition", "room"],
    ],
)
def test_conditions_are_limited_to_clean_validation_data(
    options: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    argv = ["eval", *options, "--output-dir", str(tmp_path / "r")]
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def test_judge_applies_the_rule_to_stored_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, output = str(_STORED / "pl"), tmp_path / "judge.json"
    argv = ["judge", "--baseline", run, "--candidate", run, "--clean", "--output", str(output)]

    assert cli.main(argv) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert (report["verdict"], report["max_loss"]) == ("loss ruled out", 0.005)
    assert report["decided_on"] == "WER"
    assert "limit 0.5: loss ruled out" in capsys.readouterr().out
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR


def test_judge_refuses_runs_that_do_not_belong_together(tmp_path: Path) -> None:
    pl, en = str(_STORED / "pl"), str(_STORED / "en")
    target = ["--output", str(tmp_path / "judge.json")]
    argv = ["judge", "--baseline", pl, "--candidate"]
    assert cli.main([*argv, en, *target]) == cli.EXIT_DATA_ERROR
    assert cli.main([*argv, pl, en, *target]) == cli.EXIT_USAGE_ERROR
    twice = ["judge", "--baseline", pl, pl, "--candidate", pl, pl, *target]
    assert cli.main(twice) == cli.EXIT_DATA_ERROR


def test_confidence_reports_whether_it_is_useful(
    system_models: dict[tuple[str, str], ScriptedTranscriber],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main([*_eval_argv(tmp_path), "--confidence"]) == cli.EXIT_OK
    argv = ["confidence", "--runs", str(tmp_path / "r"), "--output", str(tmp_path / "c.json")]

    assert cli.main(argv) == cli.EXIT_OK

    assert "not decided" in capsys.readouterr().out  # three recordings prove nothing
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR
    argv = ["confidence", "--runs", str(_STORED / "nothing"), "--output", str(tmp_path / "d.json")]
    assert cli.main(argv) == cli.EXIT_DATA_ERROR


class _LanguageDetector(CTranslate2Transcriber):
    """Hears Polish in everything."""

    def __init__(self) -> None:
        super().__init__(None, None, WHISPER_MODELS["small"], "cpu", "fp32")

    def language_probabilities(self, audios: Any) -> list[dict[Language, float]]:
        scores = {Language.POLISH: 0.8, Language.ENGLISH: 0.1, Language.TURKISH: 0.1}
        return [scores for _ in audios]


def test_detect_language_reports_every_condition(
    offline_split: list[tuple[Language, Split]],
    acoustics: AcousticLibrary,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_acoustics", lambda: acoustics)
    monkeypatch.setattr(cli, "_load_transcriber", lambda *options: _LanguageDetector())
    output = tmp_path / "language.json"
    argv = ["detect-language", "--lang", "tr", "--condition", "clean", "noise-0"]

    assert cli.main([*argv, "--output", str(output)]) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["conditions"]) == {"clean", "noise-0"}
    assert report["conditions"]["clean"]["false_alarms"] == 1.0
    assert "pl 0.0%, en 100.0%" in capsys.readouterr().out


@pytest.mark.parametrize(
    "options",
    [
        ["--lang", "pl", "--dataset", "edacc"],
        ["--lang", "en", "--dataset", "edacc", "--condition", "room"],
    ],
)
def test_detect_language_refuses_impossible_data(
    options: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "_load_transcriber", _must_not_load)
    argv = ["detect-language", *options, "--output", str(tmp_path / "l.json")]
    assert cli.main(argv) == cli.EXIT_USAGE_ERROR
    (tmp_path / "l.json").write_text("{}", encoding="utf-8")
    assert cli.main([*argv[:2], "pl", *argv[-2:]]) == cli.EXIT_USAGE_ERROR


def test_nonspeech_through_the_pipeline_with_recorded_sounds(
    system_models: dict[tuple[str, str], ScriptedTranscriber],
    acoustics: AcousticLibrary,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(cli, "load_acoustics", lambda: acoustics)
    monkeypatch.setattr(_AllSpeech, "detect", lambda self, audio: [])
    output = tmp_path / "nonspeech.json"
    argv = ["nonspeech", "--model", "bitig-large-v1", "--recorded", "--voice-detection"]

    assert cli.main([*argv, "--output", str(output)]) == cli.EXIT_OK

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["voice_detection"] is True
    assert report["languages"]["tr"]["groups"] == {
        "generated": {"clips": 57, "clips_with_text": 0},
        "recorded": {"clips": 4, "clips_with_text": 0},
    }
