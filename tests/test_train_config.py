"""Tests for the strict TOML training configuration."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

import pytest

from polyglotspeech.data.fleurs import FLEURS_REVISION
from polyglotspeech.languages import Language
from polyglotspeech.train.config import ConfigError, load_config, parse_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _e1() -> dict[str, Any]:
    with (CONFIGS / "e1_lora_pl.toml").open("rb") as handle:
        return tomllib.load(handle)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.toml")), ids=lambda p: p.name)
def test_committed_configs_are_valid(path: Path) -> None:
    config = load_config(path)
    assert config.language is Language.POLISH
    assert config.dataset_revision == FLEURS_REVISION


def test_e1_values_are_parsed_with_types() -> None:
    config = parse_config(_e1())

    assert config.lora.r == 16
    assert config.lora.target_modules == ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    assert config.optimization.learning_rate == pytest.approx(3e-4)
    assert isinstance(config.optimization.num_train_epochs, float)  # TOML int accepted
    assert config.optimization.max_steps is None
    assert config.train_limit is None
    assert config.evaluation.eval_limit is None
    data = config.to_dict()
    assert data["language"] == "pl"
    assert data["lora"]["target_modules"][0] == "q_proj"


def test_smoke_test_measures_the_memory_of_e1() -> None:
    # Everything that determines GPU memory per step must match, or the smoke test proves
    # nothing about E1 (run 1 of the smoke test ran out of memory with a micro-batch of 16).
    e1 = load_config(CONFIGS / "e1_lora_pl.toml")
    smoke = load_config(CONFIGS / "smoke_lora_pl.toml")

    assert smoke.base_model == e1.base_model
    assert smoke.lora == e1.lora
    assert smoke.spec_augment == e1.spec_augment
    for name in ("per_device_train_batch_size", "gradient_accumulation_steps", "fp16"):
        assert getattr(smoke.optimization, name) == getattr(e1.optimization, name), name
    assert smoke.evaluation.per_device_eval_batch_size == e1.evaluation.per_device_eval_batch_size
    effective = (
        e1.optimization.per_device_train_batch_size * e1.optimization.gradient_accumulation_steps
    )
    assert effective == 32


def _with(section: str, key: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(_e1())
    data[section][key] = value
    return data


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_with("lora", "rank", 8), r"Unknown keys in \[lora\]: rank"),
        (_with("lora", "r", "16"), "lora.r must be int"),
        (_with("lora", "r", True), "lora.r must be int"),
        (_with("lora", "r", 0), "lora.r must be positive"),
        (_with("lora", "dropout", 1.0), r"lora.dropout must be in \[0, 1\)"),
        (_with("lora", "target_modules", []), "target_modules must not be empty"),
        (_with("lora", "target_modules", "q_proj"), "list of strings"),
        (_with("optimization", "fp16", 1), "optimization.fp16 must be bool"),
        (_with("optimization", "weight_decay", -0.1), "must not be negative"),
        (_with("optimization", "max_steps", 0), "max_steps must be positive"),
        (_with("evaluation", "eval_limit", -1), "eval_limit must be positive"),
        (_with("model", "revision", "main"), "40-character"),
        (_with("data", "revision", "0" * 40), "pinned FLEURS revision"),
        (_with("data", "language", "de"), "de"),
        (_with("data", "train_limit", 0), "train_limit must be positive"),
        (_with("run", "hub_repo", "no-owner"), "owner"),
        (_with("run", "lora", {}), r"Unknown keys in \[run\]"),
    ],
)
def test_invalid_values_are_rejected(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_missing_and_unknown_sections_and_keys_are_rejected() -> None:
    data = _e1()
    del data["optimization"]["learning_rate"]
    with pytest.raises(ConfigError, match=r"Missing key optimization\.learning_rate"):
        parse_config(data)
    data = _e1()
    del data["lora"]
    with pytest.raises(ConfigError, match="Missing sections: lora"):
        parse_config(data)
    with pytest.raises(ConfigError, match="Unknown sections: extra"):
        parse_config({**_e1(), "extra": {}})
    with pytest.raises(ConfigError, match=r"\[lora\] must be a table"):
        parse_config({**_e1(), "lora": 3})


def test_invalid_toml_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[run\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(path)
