"""Evaluation runs: transcribe a split, score it and store reproducible results.

A run directory contains:

* ``summary.json``: configuration, environment and corpus metrics.
* ``utterances.jsonl``: one line per utterance with raw and normalised texts and counts,
  so that error analysis and confidence intervals can be computed later without
  re-running the model.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from importlib import metadata
from itertools import batched
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from polyglotspeech.asr.confidence import Hypothesis
from polyglotspeech.asr.whisper import (
    AdapterSpec,
    DecodingConfig,
    ModelSpec,
    Recognizer,
    Transcriber,
    is_long_form,
)
from polyglotspeech.data.conversations import replace_words
from polyglotspeech.data.fleurs import FLEURS_REPO_ID, Split
from polyglotspeech.eval.metrics import ErrorCounts, char_errors, total, word_errors
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

SUMMARY_FILE = "summary.json"
UTTERANCES_FILE = "utterances.jsonl"
_REPORTED_PACKAGES = (
    "polyglotspeech",
    "torch",
    "transformers",
    "ctranslate2",
    "transcribe-cpp",
    "peft",
    "jiwer",
    "numpy",
    "pyarrow",
)


class Sample(Protocol):
    """An utterance to evaluate (a FLEURS or an MLS sample)."""

    @property
    def row_index(self) -> int: ...

    @property
    def sample_id(self) -> int: ...

    @property
    def speaker_id(self) -> str | None: ...

    @property
    def position(self) -> int | None: ...

    @property
    def audio(self) -> npt.NDArray[np.float32]: ...

    @property
    def duration_seconds(self) -> float: ...

    @property
    def raw_transcription(self) -> str: ...


@dataclass(frozen=True, slots=True)
class UtteranceResult:
    """Scoring of one utterance. ``reference`` is the dataset's raw transcription.

    ``row_index`` identifies the utterance. ``sample_id`` identifies a group of dependent
    utterances (every recording of one FLEURS sentence, a block of consecutive MLS segments)
    and must not be used to pair utterances across runs.
    """

    row_index: int
    sample_id: int
    duration_seconds: float
    long_form: bool
    reference: str
    hypothesis: str
    reference_normalized: str
    hypothesis_normalized: str
    words: ErrorCounts
    chars: ErrorCounts
    speaker_id: str | None = None
    position: int | None = None  # place in the speaker's reading order (MLS)
    group: str | None = None  # the accent (EdAcc)
    confidence: float | None = None  # if it was recorded and the engine reports one


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Everything that determines the result of a run."""

    language: Language
    split: Split
    model: ModelSpec
    decoding: DecodingConfig
    batch_size: int
    limit: int | None
    dataset_revision: str
    normalizer_version: str
    dataset_repo_id: str = FLEURS_REPO_ID
    adapter: AdapterSpec | None = None  # LoRA adapter merged into the model, if any
    babble_snr_db: float | None = None  # competing talkers added to the audio, if any
    precision: str | None = None  # of the model's weights and arithmetic, e.g. fp16
    engine: str | None = None  # the software that runs the model
    max_seconds: int | None = None  # longer utterances were left out
    condition: str | None = None  # noise and room added to the audio, if any
    voice_detection: bool = False  # the model received only the detected speech
    detection_mode: str | None = None  # what the voice detection hears and removes
    word_replacements: Mapping[str, str] | None = None  # applied to both texts before scoring


def evaluate(
    transcriber: Transcriber,
    samples: Iterable[Sample],
    language: Language,
    batch_size: int,
    recognizer: Recognizer | None = None,
    word_replacements: Mapping[str, str] | None = None,
) -> Iterator[UtteranceResult]:
    """Transcribe samples in batches and score each one against its reference.

    Args:
        transcriber: The model.
        samples: What to transcribe.
        language: The selected language.
        batch_size: Recordings per call.
        recognizer: Used instead of the model if given, to record confidences or to put voice
            detection in front of it.
        word_replacements: Whole words to replace in both normalised texts, or to remove.
    """

    def prepare(text: str) -> str:
        normalized = normalize(text, language)
        return replace_words(normalized, word_replacements) if word_replacements else normalized

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    for batch in batched(samples, batch_size):
        audios = [sample.audio for sample in batch]
        if recognizer:
            hypotheses = recognizer.recognize(audios, language)
        else:
            hypotheses = [Hypothesis(text) for text in transcriber.transcribe(audios, language)]
        if len(hypotheses) != len(batch):
            raise RuntimeError(
                f"Transcriber returned {len(hypotheses)} texts for {len(batch)} utterances"
            )
        for sample, hypothesis in zip(batch, hypotheses, strict=True):
            reference_normalized = prepare(sample.raw_transcription)
            hypothesis_normalized = prepare(hypothesis.text)
            yield UtteranceResult(
                row_index=sample.row_index,
                sample_id=sample.sample_id,
                duration_seconds=sample.duration_seconds,
                long_form=is_long_form(sample.audio),
                reference=sample.raw_transcription,
                hypothesis=hypothesis.text,
                reference_normalized=reference_normalized,
                hypothesis_normalized=hypothesis_normalized,
                words=word_errors(reference_normalized, hypothesis_normalized),
                chars=char_errors(reference_normalized, hypothesis_normalized),
                speaker_id=sample.speaker_id,
                position=sample.position,
                group=getattr(sample, "group", None),
                confidence=hypothesis.confidence,
            )


def _counts_dict(counts: ErrorCounts) -> dict[str, int | float]:
    return {**asdict(counts), "reference_length": counts.reference_length}


def summarize(results: Iterable[UtteranceResult]) -> dict[str, Any]:
    """Corpus metrics: WER and CER as total errors over total reference length."""
    results = list(results)
    if not results:
        raise ValueError("Cannot summarise an empty run")
    words = total(r.words for r in results)
    chars = total(r.chars for r in results)
    return {
        "num_utterances": len(results),
        "audio_hours": sum(r.duration_seconds for r in results) / 3600,
        "wer": words.error_rate,
        "cer": chars.error_rate,
        "words": _counts_dict(words),
        "chars": _counts_dict(chars),
        "empty_hypotheses": sum(not r.hypothesis_normalized for r in results),
        "long_form_utterances": sum(r.long_form for r in results),
    }


def installed_commit() -> str | None:
    """Commit hash of the installed package, as recorded by pip in ``direct_url.json``.

    Only a package installed from a Git URL has one; ``None`` otherwise (for example in a
    development checkout). Notebooks use it to check that the code they run is the code
    they pinned: pip keeps an installed package of the same version even when the Git
    commit differs, unless ``--force-reinstall`` is given.
    """
    try:
        direct_url = metadata.distribution("polyglotspeech").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not direct_url:
        return None
    commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
    return str(commit) if commit else None


def environment_info(device: str, device_name: str | None) -> dict[str, Any]:
    """Software and hardware details that a result depends on."""
    versions: dict[str, str | None] = {}
    for package in _REPORTED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": device,
        "device_name": device_name,
        "packages": versions,
        "installed_commit": installed_commit(),
    }


def _config_dict(config: RunConfig) -> dict[str, Any]:
    return {
        "language": config.language.value,
        "split": config.split.value,
        "model": {"repo_id": config.model.repo_id, "revision": config.model.revision},
        "adapter": asdict(config.adapter) if config.adapter else None,
        "decoding": asdict(config.decoding),
        "batch_size": config.batch_size,
        "limit": config.limit,
        "dataset": {"repo_id": config.dataset_repo_id, "revision": config.dataset_revision},
        "normalizer_version": config.normalizer_version,
        "babble_snr_db": config.babble_snr_db,
        "precision": config.precision,
        "engine": config.engine,
        "max_seconds": config.max_seconds,
        "condition": config.condition,
        "voice_detection": config.voice_detection,
        "detection_mode": config.detection_mode,
        "word_replacements": dict(config.word_replacements) if config.word_replacements else None,
    }


def write_run(
    output_dir: Path,
    config: RunConfig,
    environment: dict[str, Any],
    results: list[UtteranceResult],
    elapsed_seconds: float,
) -> Path:
    """Write ``summary.json`` and ``utterances.jsonl``; refuse to overwrite a run.

    Each utterance is keyed by its unique ``row_index``; duplicates are rejected so that
    later paired comparisons cannot mix up recordings of the same sentence.

    Returns:
        The path of ``summary.json``.
    """
    row_indices = [result.row_index for result in results]
    if len(set(row_indices)) != len(row_indices):
        raise ValueError("Results contain the same row_index more than once")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} already contains a run; choose another directory")
    summary = {
        "config": _config_dict(config),
        "environment": environment,
        "elapsed_seconds": elapsed_seconds,
        "metrics": summarize(results),  # validates the results before anything is written
    }

    # Files are written to a sibling directory that is renamed into place at the end, so
    # output_dir exists only for a complete run and an interrupted run leaves no partial
    # result behind that could be mistaken for a finished one.
    staging_dir = output_dir.with_name(f".{output_dir.name}.partial")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)  # left over from an interrupted run
    staging_dir.mkdir(parents=True)

    with (staging_dir / UTTERANCES_FILE).open("w", encoding="utf-8") as handle:
        for result in results:
            record = asdict(result)
            record["words"] = _counts_dict(result.words)
            record["chars"] = _counts_dict(result.chars)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    (staging_dir / SUMMARY_FILE).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if output_dir.exists():
        output_dir.rmdir()  # empty, checked above; a directory cannot replace another
    staging_dir.rename(output_dir)
    return output_dir / SUMMARY_FILE
