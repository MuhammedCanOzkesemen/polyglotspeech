"""Training configuration, read from a committed TOML file.

Parsing is strict: unknown keys, missing keys and values of the wrong type are errors, so a
typo cannot silently fall back to a default. Everything that determines a training run is in
the file; the resolved configuration is stored with the run.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

from polyglotspeech.asr.whisper import ModelSpec
from polyglotspeech.data.fleurs import FLEURS_REVISION
from polyglotspeech.languages import Language, parse_language

_HASH_LENGTH = 40


class ConfigError(ValueError):
    """The training configuration is invalid."""


@dataclass(frozen=True, slots=True)
class LoraSettings:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]

    def __post_init__(self) -> None:
        _positive("lora.r", self.r)
        _positive("lora.alpha", self.alpha)
        _probability("lora.dropout", self.dropout)
        if not self.target_modules:
            raise ConfigError("lora.target_modules must not be empty")


@dataclass(frozen=True, slots=True)
class SpecAugmentSettings:
    """Whisper's built-in SpecAugment, applied to input features during training only."""

    mask_time_prob: float
    mask_feature_prob: float

    def __post_init__(self) -> None:
        _probability("spec_augment.mask_time_prob", self.mask_time_prob)
        _probability("spec_augment.mask_feature_prob", self.mask_feature_prob)


@dataclass(frozen=True, slots=True)
class OptimizationSettings:
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    max_grad_norm: float
    num_train_epochs: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    fp16: bool
    max_steps: int | None = None  # overrides num_train_epochs (smoke tests)

    def __post_init__(self) -> None:
        _positive("optimization.learning_rate", self.learning_rate)
        _probability("optimization.warmup_ratio", self.warmup_ratio)
        if self.weight_decay < 0:
            raise ConfigError("optimization.weight_decay must not be negative")
        _positive("optimization.max_grad_norm", self.max_grad_norm)
        _positive("optimization.num_train_epochs", self.num_train_epochs)
        _positive("optimization.per_device_train_batch_size", self.per_device_train_batch_size)
        _positive("optimization.gradient_accumulation_steps", self.gradient_accumulation_steps)
        if self.max_steps is not None:
            _positive("optimization.max_steps", self.max_steps)


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    eval_steps: int
    early_stopping_patience: int
    per_device_eval_batch_size: int
    eval_limit: int | None = None  # first N validation utterances (smoke tests only)

    def __post_init__(self) -> None:
        _positive("evaluation.eval_steps", self.eval_steps)
        _positive("evaluation.early_stopping_patience", self.early_stopping_patience)
        _positive("evaluation.per_device_eval_batch_size", self.per_device_eval_batch_size)
        if self.eval_limit is not None:
            _positive("evaluation.eval_limit", self.eval_limit)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """A complete, validated training configuration."""

    name: str
    language: Language
    base_model: ModelSpec
    dataset_revision: str
    seed: int
    hub_repo: str
    train_limit: int | None
    lora: LoraSettings
    spec_augment: SpecAugmentSettings
    optimization: OptimizationSettings
    evaluation: EvaluationSettings

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form, stored with every run."""
        data = asdict(self)
        data["language"] = self.language.value
        data["lora"]["target_modules"] = list(self.lora.target_modules)
        return data


def _positive(name: str, value: float) -> None:
    if value <= 0:
        raise ConfigError(f"{name} must be positive, got {value!r}")


def _probability(name: str, value: float) -> None:
    if not 0 <= value < 1:
        raise ConfigError(f"{name} must be in [0, 1), got {value!r}")


def _check_type(name: str, value: Any, annotation: str) -> Any:
    """Check a TOML value against a field annotation; ints are accepted for floats.

    With postponed evaluation, ``dataclasses.Field.type`` is the annotation as written in
    this module, so only the forms used here need to be understood.
    """
    optional = annotation.endswith(" | None")
    base = annotation.removesuffix(" | None")
    if value is None and optional:
        return None
    if base == "tuple[str, ...]":
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return tuple(value)
        raise ConfigError(f"{name} must be a list of strings")
    allowed: dict[str, tuple[type, ...]] = {
        "int": (int,),
        "float": (int, float),
        "bool": (bool,),
        "str": (str,),
    }
    # bool is a subclass of int; reject it where a number is expected.
    if (isinstance(value, bool) and base != "bool") or not isinstance(value, allowed[base]):
        raise ConfigError(f"{name} must be {base}, got {type(value).__name__}")
    if base == "float":
        return float(cast("float", value))  # int or float, checked above
    return value


def _build[S](cls: type[S], data: Any, section: str) -> S:
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}] must be a table")
    # mypy cannot tell that S is a dataclass; every caller passes one.
    known = {field.name: str(field.type) for field in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"Unknown keys in [{section}]: {', '.join(unknown)}")
    values: dict[str, Any] = {}
    for key, annotation in known.items():
        if key not in data:
            if annotation.endswith(" | None"):
                values[key] = None
                continue
            raise ConfigError(f"Missing key {section}.{key}")
        values[key] = _check_type(f"{section}.{key}", data[key], annotation)
    return cls(**values)


def parse_config(data: dict[str, Any]) -> TrainConfig:
    """Validate a parsed TOML document and build a :class:`TrainConfig`.

    Raises:
        ConfigError: If a key is unknown or missing, or a value is invalid.
    """
    sections = {"run", "model", "data", "lora", "spec_augment", "optimization", "evaluation"}
    unknown = sorted(set(data) - sections)
    if unknown:
        raise ConfigError(f"Unknown sections: {', '.join(unknown)}")
    missing = sorted(sections - set(data))
    if missing:
        raise ConfigError(f"Missing sections: {', '.join(missing)}")

    run = _build(_RunSection, data["run"], "run")
    model = _build(_ModelSection, data["model"], "model")
    dataset = _build(_DataSection, data["data"], "data")
    if len(model.revision) != _HASH_LENGTH:
        raise ConfigError("model.revision must be a full 40-character commit hash")
    if dataset.revision != FLEURS_REVISION:
        raise ConfigError(
            f"data.revision {dataset.revision} differs from the pinned FLEURS revision "
            f"{FLEURS_REVISION}"
        )
    if dataset.train_limit is not None:
        _positive("data.train_limit", dataset.train_limit)
    try:
        language = parse_language(dataset.language)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if "/" not in run.hub_repo:
        raise ConfigError("run.hub_repo must be '<owner>/<name>'")

    return TrainConfig(
        name=run.name,
        language=language,
        base_model=ModelSpec(model.repo_id, model.revision),
        dataset_revision=dataset.revision,
        seed=run.seed,
        hub_repo=run.hub_repo,
        train_limit=dataset.train_limit,
        lora=_build(LoraSettings, data["lora"], "lora"),
        spec_augment=_build(SpecAugmentSettings, data["spec_augment"], "spec_augment"),
        optimization=_build(OptimizationSettings, data["optimization"], "optimization"),
        evaluation=_build(EvaluationSettings, data["evaluation"], "evaluation"),
    )


def load_config(path: Path) -> TrainConfig:
    """Read and validate a TOML training configuration."""
    with path.open("rb") as handle:
        try:
            data = tomllib.load(handle)
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(f"{path.name} is not valid TOML: {error}") from error
    return parse_config(data)


@dataclass(frozen=True, slots=True)
class _RunSection:
    name: str
    seed: int
    hub_repo: str


@dataclass(frozen=True, slots=True)
class _ModelSection:
    repo_id: str
    revision: str


@dataclass(frozen=True, slots=True)
class _DataSection:
    language: str
    revision: str
    train_limit: int | None = None
