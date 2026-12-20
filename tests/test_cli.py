from __future__ import annotations

from pathlib import Path

import pytest

from polyglotspeech import cli
from polyglotspeech.data import Split
from polyglotspeech.languages import Language
from tests.conftest import FleursParquetFactory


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
