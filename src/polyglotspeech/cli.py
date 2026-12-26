"""Command-line interface.

Usage examples::

    polyglotspeech transcribe recording.wav --lang tr
    polyglotspeech data info --lang pl --split validation
    polyglotspeech eval --lang pl --split validation --output-dir results/validation/pl
    polyglotspeech eval --lang pl --split test --final-test --output-dir results/test/pl
    polyglotspeech eval --lang pl --split validation --dataset mls --output-dir results/mls/pl
    polyglotspeech compare --baseline results/a/pl --candidate results/b/pl --output cmp.json
    polyglotspeech bench --lang pl --batch-size 1 --output bench.json
    polyglotspeech nonspeech --model medium --output nonspeech.json
    polyglotspeech memory --route pl=cohere-transcribe-2 --route tr=large-v3 --output mem.json
    polyglotspeech eval --model cohere-transcribe-2 --lang en --split validation --output-dir r/en
    polyglotspeech eval --lang tr --split validation --condition noise-5 room --output-dir r/tr
    polyglotspeech judge --baseline a/noise-5 a/room --candidate b/noise-5 b/room --output j.json
    polyglotspeech train --config configs/e1_lora_pl.toml --output-dir runs/e1
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import os
import re
import signal
import socket
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from polyglotspeech import __version__
from polyglotspeech.asr.cohere import COHERE_LANGUAGES, COHERE_MODELS, CohereTranscriber
from polyglotspeech.asr.engines import (
    CTRANSLATE2,
    ENGINE_FILES,
    ENGINES,
    TRANSFORMERS,
    CTranslate2Transcriber,
    has_files,
    load_engine,
)
from polyglotspeech.asr.router import LanguageRouter
from polyglotspeech.asr.whisper import (
    ADAPTER_SUBFOLDER,
    FP16,
    FP32,
    MODEL_LANGUAGES,
    WHISPER_MODELS,
    WHISPER_SAMPLE_RATE,
    AdapterSpec,
    ModelSpec,
    Recognizer,
    Transcriber,
    WhisperTranscriber,
    default_device,
)
from polyglotspeech.data import (
    AMI_HEADSET,
    AMI_TABLE,
    EDACC,
    FLEURS_REPO_ID,
    FLEURS_REVISION,
    MEDIASPEECH_REPO_ID,
    MEDIASPEECH_REVISION,
    MLS_REPO_ID,
    MLS_REVISION,
    SPOKEN_WORDS,
    ConversationSet,
    FleursFormatError,
    Split,
    compute_split_stats,
    download_conversations,
    download_mediaspeech,
    download_mls_dev,
    download_split,
    iter_conversation_samples,
    iter_mediaspeech_samples,
    iter_mls_samples,
    iter_samples,
    load_acoustics,
    load_session,
)
from polyglotspeech.languages import Language, get_spec, parse_language
from polyglotspeech.text import NORMALIZER_VERSION

if TYPE_CHECKING:
    from polyglotspeech.eval.run import RunConfig, Sample

EXIT_OK = 0
EXIT_USAGE_ERROR = 2
EXIT_DATA_ERROR = 3

MODELS = {**WHISPER_MODELS, **COHERE_MODELS}

_PIECE_SECONDS = 30.0  # the most the pipeline sends to a model at once


@dataclass(frozen=True, slots=True)
class ExtraDataset:
    """Validation data next to FLEURS, for one language."""

    language: Language
    repo_id: str
    revision: str
    samples: Callable[[int | None], Iterable[Any]]
    conditions: bool = False  # whether noise and rooms may be added
    word_replacements: Mapping[str, str] | None = None


def _conversations(source: ConversationSet) -> ExtraDataset:
    return ExtraDataset(
        Language.ENGLISH,
        source.repo_id,
        source.revision,
        lambda limit: iter_conversation_samples(source, download_conversations(source), limit),
        word_replacements=SPOKEN_WORDS,
    )


_EXTRA_DATASETS = {
    "mls": ExtraDataset(
        Language.POLISH,
        MLS_REPO_ID,
        MLS_REVISION,
        lambda limit: iter_mls_samples(download_mls_dev(), limit=limit),
    ),
    "mediaspeech": ExtraDataset(
        Language.TURKISH,
        MEDIASPEECH_REPO_ID,
        MEDIASPEECH_REVISION,
        lambda limit: iter_mediaspeech_samples(download_mediaspeech(), limit=limit),
        conditions=True,
    ),
    "ami-headset": _conversations(AMI_HEADSET),
    "ami-table": _conversations(AMI_TABLE),
    "edacc": _conversations(EDACC),
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Choice:
    """A model and the engine that runs it."""

    name: str
    engine: str = TRANSFORMERS

    @property
    def model(self) -> ModelSpec:
        return MODELS[self.name]

    def __str__(self) -> str:
        return self.name if self.engine == TRANSFORMERS else f"{self.name}@{self.engine}"


# The names in polyglotspeech.pipeline.speech, which is imported only when needed.
_DETECTION_MODES = ("trim", "leveled", "gate")
# The names in polyglotspeech.eval.conditions, which is imported only when needed.
_CONDITIONS = ("clean", "noise-10", "noise-5", "noise-0", "room", "room-noise-10", "waiting")


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _commit_hash(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("must be a full 40-character lower-case commit hash")
    return value


def _pinned_adapter(value: str) -> AdapterSpec:
    repo_id, _, revision = value.partition("@")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise argparse.ArgumentTypeError("must be OWNER/REPO@COMMIT")
    return AdapterSpec(repo_id, _commit_hash(revision))


def _adapter_path(value: str) -> str:
    if not re.fullmatch(r"adapter|checkpoints/checkpoint-\d+", value):
        raise argparse.ArgumentTypeError("must be 'adapter' or 'checkpoints/checkpoint-STEP'")
    return value


def _adapter_scale(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return number


def _adapter(args: argparse.Namespace) -> AdapterSpec | None:
    """The adapter options combined. Options that would be ignored are an error."""
    if args.adapter is None:
        if args.adapter_path != ADAPTER_SUBFOLDER or args.adapter_scale != 1:
            raise argparse.ArgumentTypeError("--adapter-path and --adapter-scale need --adapter")
        return None
    if args.model not in WHISPER_MODELS or args.engine != TRANSFORMERS:
        raise argparse.ArgumentTypeError("--adapter needs a Whisper model in transformers")
    return AdapterSpec(
        args.adapter.repo_id, args.adapter.revision, args.adapter_path, args.adapter_scale
    )


def _route(value: str) -> tuple[Language, Choice]:
    code, _, choice = value.partition("=")
    language = parse_language(code)
    model, _, engine = choice.partition("@")
    if model not in MODELS:
        raise argparse.ArgumentTypeError(f"unknown model {model!r}, expected {', '.join(MODELS)}")
    if engine and engine not in ENGINES:
        raise argparse.ArgumentTypeError(
            f"unknown engine {engine!r}, expected {', '.join(ENGINES)}"
        )
    return language, Choice(model, engine or TRANSFORMERS)


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=tuple(MODELS),
        default="small",
        help="Whisper or Cohere model, pinned to a commit (default: small)",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default=TRANSFORMERS,
        help="the others need requirements/engines.txt (default: transformers)",
    )
    parser.add_argument(
        "--adapter",
        type=_pinned_adapter,
        default=None,
        metavar="OWNER/REPO@COMMIT",
        help="merge the LoRA adapter of a training run into its base model (needs [train])",
    )
    parser.add_argument(
        "--adapter-path",
        type=_adapter_path,
        default=ADAPTER_SUBFOLDER,
        metavar="PATH",
        help="directory in the adapter repository, e.g. checkpoints/checkpoint-50",
    )
    parser.add_argument(
        "--adapter-scale",
        type=_adapter_scale,
        default=1.0,
        metavar="S",
        help="strength of the adapter, above 0 and at most 1 (diagnosis only)",
    )
    parser.add_argument("--device", default=None, help="e.g. cuda or cpu (default: auto)")
    parser.add_argument(
        "--precision",
        choices=(FP16, FP32),
        default=None,
        help="default: fp16 on a GPU, fp32 on a CPU",
    )


def _add_models(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--route",
        type=_route,
        action="append",
        required=True,
        metavar="LANG=MODEL[@ENGINE]",
        help="the model that transcribes a language; repeat it for every language",
    )
    parser.add_argument("--device", default=None, help="e.g. cuda or cpu (default: auto)")


def _add_route_options(parser: argparse.ArgumentParser) -> None:
    _add_models(parser)
    parser.add_argument("--output", type=Path, required=True, metavar="FILE")


def _add_language(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang",
        type=parse_language,
        required=True,
        metavar="{" + ",".join(lang.value for lang in Language) + "}",
        help="language code",
    )


def _add_language_and_split(parser: argparse.ArgumentParser) -> None:
    _add_language(parser)
    parser.add_argument("--split", type=Split, choices=list(Split), required=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polyglotspeech", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress messages")
    commands = parser.add_subparsers(dest="command", required=True)

    transcription = commands.add_parser(
        "transcribe", help="transcribe one recording of at most 60 seconds (needs [asr])"
    )
    transcription.add_argument("file", type=Path, help="WAV, FLAC, Ogg or MP3")
    _add_language(transcription)
    _add_model_options(transcription)
    transcription.set_defaults(model="large-v3")
    transcription.add_argument(
        "--json", action="store_true", help="print the text with warnings and times as JSON"
    )

    data = commands.add_parser("data", help="dataset commands")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    info = data_commands.add_parser("info", help="download a FLEURS split and summarise it")
    _add_language_and_split(info)
    info.add_argument(
        "--decode",
        type=_positive_int,
        default=None,
        metavar="N",
        help="also decode the first N utterances to verify the audio",
    )

    evaluation = commands.add_parser(
        "eval", help="transcribe a split and score the transcripts (needs [asr])"
    )
    _add_language_and_split(evaluation)
    evaluation.add_argument(
        "--dataset",
        choices=("fleurs", *_EXTRA_DATASETS),
        default="fleurs",
        help="validation only: mls is Polish, mediaspeech Turkish, the others English",
    )
    evaluation.add_argument(
        "--condition",
        choices=_CONDITIONS,
        nargs="+",
        default=None,
        help="add real noise (dB) or a room; one run per condition in a subdirectory "
        "(FLEURS validation and mediaspeech)",
    )
    evaluation.add_argument(
        "--confidence",
        action="store_true",
        help="record how sure the model was of every text, if its engine reports it",
    )
    _add_voice_detection(evaluation)
    evaluation.add_argument(
        "--babble-snr",
        type=float,
        choices=(20.0, 10.0, 5.0, 0.0),
        default=None,
        metavar="DB",
        help="add competing talkers at 20, 10, 5 or 0 dB (FLEURS validation only)",
    )
    _add_model_options(evaluation)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=_positive_int, default=16)
    evaluation.add_argument("--limit", type=_positive_int, default=None, metavar="N")
    evaluation.add_argument(
        "--max-seconds",
        type=_positive_int,
        default=None,
        metavar="S",
        help="leave out longer utterances; the pipeline never sends a model more than 30 s",
    )
    evaluation.add_argument(
        "--expect-commit",
        type=_commit_hash,
        default=None,
        metavar="SHA",
        help="refuse to run unless the installed package comes from this full Git commit",
    )
    evaluation.add_argument(
        "--final-test",
        action="store_true",
        help="required for --split test: the test split is for final evaluation only",
    )

    comparison = commands.add_parser(
        "compare", help="compare two evaluation runs: bootstrap intervals and error analysis"
    )
    comparison.add_argument("--baseline", type=Path, required=True, metavar="DIR")
    comparison.add_argument("--candidate", type=Path, required=True, metavar="DIR")
    comparison.add_argument("--output", type=Path, required=True, metavar="FILE")
    comparison.add_argument(
        "--require-same-environment",
        action="store_true",
        help="fail, instead of printing a note, if GPU, package versions, code or batch differ",
    )

    judge = commands.add_parser(
        "judge", help="apply the rule for difficult conditions to one or several pairs of runs"
    )
    judge.add_argument("--baseline", type=Path, nargs="+", required=True, metavar="DIR")
    judge.add_argument("--candidate", type=Path, nargs="+", required=True, metavar="DIR")
    judge.add_argument(
        "--clean",
        action="store_true",
        help="clean speech: a limit of 0.5 instead of 2 points, on the standard WER",
    )
    judge.add_argument("--output", type=Path, required=True, metavar="FILE")

    confidence = commands.add_parser(
        "confidence", help="test whether a confidence finds bad texts that other checks miss"
    )
    confidence.add_argument("--runs", type=Path, nargs="+", required=True, metavar="DIR")
    confidence.add_argument("--output", type=Path, required=True, metavar="FILE")

    detection = commands.add_parser(
        "detect-language",
        help="test whether language detection notices a wrongly selected language (needs [asr])",
    )
    _add_language(detection)
    detection.add_argument(
        "--model",
        choices=[name for name, model in MODELS.items() if model in ENGINE_FILES[CTRANSLATE2]],
        default="small",
        help="Whisper model, run with CTranslate2 (default: small)",
    )
    detection.add_argument("--dataset", choices=("fleurs", *_EXTRA_DATASETS), default="fleurs")
    detection.add_argument("--condition", choices=_CONDITIONS, nargs="+", default=["clean"])
    detection.add_argument("--limit", type=_positive_int, default=None, metavar="N")
    detection.add_argument("--device", default=None, help="e.g. cuda or cpu (default: auto)")
    detection.add_argument("--output", type=Path, required=True, metavar="FILE")

    bench = commands.add_parser(
        "bench", help="measure transcription speed on FLEURS validation audio (needs [asr])"
    )
    bench.add_argument("--lang", type=parse_language, required=True, metavar="LANG")
    bench.add_argument("--limit", type=_positive_int, default=100, metavar="N")
    bench.add_argument("--batch-size", type=_positive_int, default=1)
    bench.add_argument("--repeats", type=_positive_int, default=3)
    bench.add_argument("--output", type=Path, required=True, metavar="FILE")
    _add_model_options(bench)

    nonspeech = commands.add_parser(
        "nonspeech", help="count text invented for silence and noise, per language (needs [asr])"
    )
    nonspeech.add_argument("--output", type=Path, required=True, metavar="FILE")
    nonspeech.add_argument(
        "--recorded", action="store_true", help="add 200 recorded noises and rooms"
    )
    _add_voice_detection(nonspeech)
    _add_model_options(nonspeech)

    memory = commands.add_parser(
        "memory",
        help="measure the memory of a whole system, with all its models loaded (needs [asr])",
    )
    _add_route_options(memory)
    memory.add_argument(
        "--limit",
        type=_positive_int,
        default=16,
        metavar="N",
        help="transcribe the N longest validation utterances of each language",
    )

    system = commands.add_parser(
        "system",
        help="measure how long users wait for the whole system, by language (needs [asr])",
    )
    _add_route_options(system)
    system.add_argument(
        "--limit", type=_positive_int, default=50, metavar="N", help="recordings per language"
    )
    system.add_argument(
        "--users",
        type=_positive_int,
        nargs="+",
        default=[1, 2, 4],
        metavar="N",
        help="how many users send requests at the same time (default: 1 2 4)",
    )
    system.add_argument(
        "--repeats", type=_positive_int, default=2, help="for a single user (default: 2)"
    )

    wrong = commands.add_parser(
        "wrong-language",
        help="see whether anything notices a wrongly selected language (needs [asr])",
    )
    _add_route_options(wrong)
    wrong.add_argument("--spoken", type=parse_language, required=True, metavar="LANG")
    wrong.add_argument("--limit", type=_positive_int, default=50, metavar="N")

    microphone = commands.add_parser(
        "microphone",
        help="transcribe our own recordings; texts and numbers are kept apart (needs [asr])",
    )
    _add_route_options(microphone)
    microphone.add_argument(
        "--recordings",
        type=Path,
        required=True,
        metavar="DIR",
        help="folder that was filled by tools/recorder.html",
    )
    microphone.add_argument(
        "--texts",
        type=Path,
        required=True,
        metavar="FILE",
        help="where the texts go. They are personal data; --output contains only numbers",
    )

    serve = commands.add_parser(
        "serve", help="a page with a microphone button on this computer (needs [asr])"
    )
    _add_models(serve)
    serve.add_argument(
        "--sound-check",
        type=parse_language,
        choices=(Language.POLISH, Language.ENGLISH),
        action="append",
        metavar="LANG",
        help="tell short speech in this language, pl or en, from coughs and keys; can be repeated",
    )
    serve.add_argument(
        "--live",
        type=parse_language,
        choices=(Language.POLISH,),
        action="append",
        default=[],
        metavar="LANG",
        help="show text while somebody still speaks; only pl, and only with a GPU",
    )
    serve.add_argument("--host", default="127.0.0.1", help="default: only this computer")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="name under which the page may be opened, besides localhost; can be repeated",
    )

    training = commands.add_parser(
        "train",
        help="LoRA fine-tuning on the train split, selected on validation (needs [train])",
    )
    training.add_argument("--config", type=Path, required=True, help="TOML file in configs/")
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument(
        "--expect-commit",
        type=_commit_hash,
        default=None,
        metavar="SHA",
        help="refuse to run unless the installed package comes from this full Git commit",
    )
    training.add_argument(
        "--stop-after-step",
        type=_positive_int,
        default=None,
        metavar="N",
        help="save, upload and stop at step N (tests resumption in a new session)",
    )
    return parser


def _data_info(language: Language, split: Split, decode: int | None) -> int:
    path = download_split(language, split)
    stats = compute_split_stats(path)
    spec = get_spec(language)
    print(f"FLEURS {spec.fleurs_config} / {split.value} (revision {FLEURS_REVISION[:12]})")
    print(f"  utterances : {stats.num_utterances}")
    print(f"  total      : {stats.total_hours:.2f} h")
    print(f"  mean       : {stats.mean_seconds:.2f} s")
    print(f"  min / max  : {stats.min_seconds:.2f} s / {stats.max_seconds:.2f} s")

    if decode is not None:
        decoded = 0
        decoded_seconds = 0.0
        for sample in iter_samples(path, language, limit=decode):
            decoded += 1
            decoded_seconds += sample.duration_seconds
        print(f"  decoded    : {decoded} utterances, {decoded_seconds:.1f} s, all 16 kHz mono")
    return EXIT_OK


def _load_transcriber(
    device: str | None,
    adapter: AdapterSpec | None,
    model: ModelSpec,
    precision: str | None,
    engine: str,
) -> Transcriber:
    """Load a model, with an adapter if given. Tests replace this function."""
    if engine != TRANSFORMERS:
        return load_engine(engine, model, device, precision)
    if model in COHERE_MODELS.values():
        return CohereTranscriber.from_pretrained(model, device=device, precision=precision)
    return WhisperTranscriber.from_pretrained(
        model, device=device, adapter=adapter, precision=precision
    )


def _supported_languages(model: str) -> tuple[Language, ...]:
    if model in COHERE_MODELS:
        return COHERE_LANGUAGES
    return MODEL_LANGUAGES.get(model, tuple(Language))


def _is_usable(choice: Choice, *languages: Language) -> bool:
    """Whether the engine has the model and the model knows the languages. Prints why not."""
    if not has_files(choice.engine, choice.model):
        print(f"error: there is no file of {choice.name} for {choice.engine}", file=sys.stderr)
        return False
    for language in languages:
        if language not in _supported_languages(choice.name):
            name = get_spec(language).display_name
            print(f"error: {choice.name} does not support {name}", file=sys.stderr)
            return False
    return True


def _usable_route(args: argparse.Namespace) -> dict[Language, Choice] | None:
    """The route of a command, or None after printing why it cannot run."""
    route: dict[Language, Choice] = dict(args.route)
    if len(route) != len(args.route):
        print("error: --route names a language twice", file=sys.stderr)
        return None
    if not all(_is_usable(choice, language) for language, choice in route.items()):
        return None
    if "output" in args and args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return None
    return route


def _allows_live_text(args: argparse.Namespace, route: Mapping[Language, Choice]) -> bool:
    """Live text was confirmed with one model on a GPU (docs/live-text.md). Prints the reason."""
    from polyglotspeech.pipeline.live import LIVE_MODEL

    if any(route.get(language) != Choice(LIVE_MODEL) for language in args.live):
        print(f"error: --live needs --route pl={LIVE_MODEL}", file=sys.stderr)
        return False
    if not (args.device or default_device()).startswith("cuda"):
        print("error: --live needs a GPU: without one an attempt takes seconds", file=sys.stderr)
        return False
    return True


def _device_name(device: str) -> str | None:
    if not device.startswith("cuda"):
        return None
    import torch  # optional dependency, only reached when CUDA is in use

    return str(torch.cuda.get_device_name(device))


def _peak_gpu_memory_gb(device: str) -> float | None:
    """Peak GPU memory allocated by tensors, model included; None on a CPU."""
    if not device.startswith("cuda"):
        return None
    import torch  # optional dependency, only reached when CUDA is in use

    return float(round(torch.cuda.max_memory_allocated(device) / 1e9, 3))


def _gpu_memory_gb(device: str) -> dict[str, float] | None:
    """GPU memory of this process and of the whole device; None on a CPU.

    ``peak_allocated`` is what tensors needed, ``peak_reserved`` what PyTorch took for them.
    ``device_used`` also contains the CUDA context and any other process. PyTorch keeps what it
    reserved, so read after the work it is close to the peak.
    """
    if not device.startswith("cuda"):
        return None
    import torch  # optional dependency, only reached when CUDA is in use

    free, total = torch.cuda.mem_get_info(device)
    values = {
        "allocated": torch.cuda.memory_allocated(device),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "device_used": total - free,
        "device_total": total,
    }
    return {name: round(value / 1e9, 3) for name, value in values.items()}


def _peak_host_memory_gb() -> float | None:
    """Peak main memory of this process, loading included; None where it is not Linux."""
    if not sys.platform.startswith("linux"):
        return None
    import resource  # does not exist on Windows

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 3)


def _installed_commit_matches(expected: str | None) -> bool:
    """True unless a commit is expected and the installed package comes from another one."""
    if expected is None:
        return True
    from polyglotspeech.eval.run import installed_commit

    actual = installed_commit()
    if actual == expected:
        return True
    print(
        f"error: the installed package comes from commit {actual or 'unknown'}, "
        f"not {expected}; reinstall it with pip --force-reinstall",
        file=sys.stderr,
    )
    return False


# Downloads data and the model and trains on a GPU: exercised by the Kaggle smoke notebook
# (notebooks/train_smoke.ipynb); unit tests cover its parts in tests/test_train_*.py.
def _run_training(  # pragma: no cover
    config: Any, output_dir: Path, stop_after_step: int | None
) -> int:
    """Train, resuming from the Hub. Only reachable with the ``train`` extra installed."""
    from huggingface_hub import HfApi

    from polyglotspeech.data import FleursSplit
    from polyglotspeech.eval.run import environment_info
    from polyglotspeech.train import runner
    from polyglotspeech.train.hub import download_for_resume

    api = HfApi()  # the token comes from the HF_TOKEN environment variable
    resume = download_for_resume(api, config.hub_repo, output_dir)
    language = config.language
    train_split = FleursSplit(
        download_split(language, Split.TRAIN), language, limit=config.train_limit
    )
    eval_split = FleursSplit(
        download_split(language, Split.VALIDATION), language, limit=config.evaluation.eval_limit
    )
    model, processor = runner.load_base_model(config)
    model = runner.apply_lora(model, config)
    trainable, total = runner.trainable_parameters(model)
    print(f"LoRA: {trainable:,} trainable of {total:,} parameters ({trainable / total:.2%})")
    print(f"Data: {len(train_split)} train, {len(eval_split)} validation utterances")
    print(f"Resuming from {resume.name}" if resume else "Starting from step 0")

    trainer = runner.build_trainer(
        config,
        model,
        processor,
        train_split,
        eval_split,
        output_dir,
        api,
        stop_after_step,
        evaluate_at_start=resume is None,
    )
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if stop_after_step is not None and trainer.state.global_step >= stop_after_step:
        print(f"Stopped at step {trainer.state.global_step}; checkpoint uploaded for resumption")
        return EXIT_OK

    device = str(trainer.args.device)
    environment = environment_info(device, _device_name(device))
    adapter_dir = runner.finish_run(trainer, config, output_dir, environment, api)
    outcome = runner.describe_outcome(adapter_dir / runner.RUN_INFO_FILE)
    print(f"{outcome}; run record uploaded to {config.hub_repo}")
    return EXIT_OK


def _train(args: argparse.Namespace) -> int:
    from polyglotspeech.train.config import ConfigError, load_config

    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as error:
        print(f"error: {args.config}: {error}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if not _installed_commit_matches(args.expect_commit):
        return EXIT_USAGE_ERROR
    return _run_training(config, args.output_dir, args.stop_after_step)


def _speech_only(recognizer: Recognizer, mode: str) -> Recognizer:
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SpeechOnly,
    )

    return SpeechOnly(recognizer, SileroDetector.load(DETECTION_SETTINGS[DetectionMode(mode)]))


def _add_voice_detection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--voice-detection",
        action="store_true",
        help="look for speech before the model hears a recording, as the pipeline does "
        "(needs [asr])",
    )
    parser.add_argument(
        "--detection-mode",
        choices=_DETECTION_MODES,
        default="trim",
        help="trim: only detected speech reaches the model, leveled: the same, but the detector "
        "hears every recording equally loud, gate: a recording with speech stays whole",
    )


def _in_conditions(
    samples: Iterable[Any], conditions: Sequence[str]
) -> Iterator[tuple[str, Iterable[Any]]]:
    """The same samples in every condition. The noises are downloaded only if needed."""
    from polyglotspeech.eval.conditions import CLEAN, CONDITIONS, degrade

    samples = list(samples)
    library = load_acoustics() if set(conditions) != {CLEAN} else None
    for name in conditions:
        if library is None or name == CLEAN:
            yield name, samples
        else:
            yield name, degrade(samples, CONDITIONS[name], library)


def _conditions_allowed(args: argparse.Namespace) -> bool:
    """Whether noise and rooms can be added to the chosen data. Prints why not."""
    extra = _EXTRA_DATASETS.get(args.dataset)
    if set(args.condition or ()) <= {"clean"} or (extra is None or extra.conditions):
        return True
    print("error: --condition supports FLEURS validation and mediaspeech", file=sys.stderr)
    return False


def _evaluate(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.robustness import add_babble
    from polyglotspeech.eval.run import RunConfig

    if args.split is Split.TEST and not args.final_test:
        print(
            "error: the test split is reserved for final evaluation; "
            "use --split validation, or pass --final-test deliberately",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR
    extra = _EXTRA_DATASETS.get(args.dataset)
    if extra and (args.lang is not extra.language or args.split is not Split.VALIDATION):
        print(
            f"error: --dataset {args.dataset} supports only "
            f"--lang {extra.language.value} --split validation",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR
    if args.babble_snr is not None and (extra or args.split is not Split.VALIDATION):
        print("error: --babble-snr supports only FLEURS validation", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if args.condition and (args.babble_snr is not None or args.split is not Split.VALIDATION):
        print("error: --condition supports only validation, without --babble-snr", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if not _conditions_allowed(args):
        return EXIT_USAGE_ERROR
    if not _is_usable(Choice(args.model, args.engine), args.lang):
        return EXIT_USAGE_ERROR
    if not _installed_commit_matches(args.expect_commit):
        return EXIT_USAGE_ERROR
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(f"error: {args.output_dir} already contains a run", file=sys.stderr)
        return EXIT_USAGE_ERROR

    transcriber = _load_transcriber(
        args.device, args.adapter, MODELS[args.model], args.precision, args.engine
    )
    config = RunConfig(
        language=args.lang,
        split=args.split,
        model=transcriber.model,
        decoding=transcriber.decoding,
        batch_size=args.batch_size,
        limit=args.limit,
        dataset_revision=extra.revision if extra else FLEURS_REVISION,
        normalizer_version=NORMALIZER_VERSION,
        dataset_repo_id=extra.repo_id if extra else FLEURS_REPO_ID,
        adapter=args.adapter,
        babble_snr_db=args.babble_snr,
        precision=transcriber.precision,
        engine=args.engine,
        max_seconds=args.max_seconds,
        voice_detection=args.voice_detection,
        detection_mode=args.detection_mode if args.voice_detection else None,
        word_replacements=extra.word_replacements if extra else None,
    )
    recognizer: Recognizer | None = None
    if args.voice_detection:
        recognizer = _speech_only(transcriber, args.detection_mode)
    elif args.confidence:
        recognizer = transcriber
    samples: Iterable[Sample]
    if extra:
        samples = extra.samples(args.limit)
    elif args.babble_snr is not None:
        # The noise comes from the whole split, also when only some utterances are evaluated.
        clean = list(iter_samples(download_split(args.lang, args.split), args.lang))
        samples = islice(add_babble(clean, args.babble_snr), args.limit)
    else:
        samples = iter_samples(download_split(args.lang, args.split), args.lang, limit=args.limit)
    if args.max_seconds is not None:
        samples = (s for s in samples if s.duration_seconds <= args.max_seconds)
    if not args.condition:
        _write_evaluation(args.output_dir, transcriber, recognizer, config, samples)
        return EXIT_OK
    for name, changed in _in_conditions(samples, args.condition):
        condition = None if name == "clean" else name
        _write_evaluation(
            args.output_dir / name,
            transcriber,
            recognizer,
            replace(config, condition=condition),
            changed,
        )
    return EXIT_OK


def _write_evaluation(
    output_dir: Path,
    transcriber: Transcriber,
    recognizer: Recognizer | None,
    config: RunConfig,
    samples: Iterable[Sample],
) -> None:
    from polyglotspeech.eval.run import environment_info, evaluate, summarize, write_run

    started = time.perf_counter()
    results = list(
        evaluate(
            transcriber,
            samples,
            config.language,
            config.batch_size,
            recognizer,
            config.word_replacements,
        )
    )
    elapsed = time.perf_counter() - started
    environment = environment_info(transcriber.device, _device_name(transcriber.device))
    summary_path = write_run(output_dir, config, environment, results, elapsed)
    metrics = summarize(results)
    name = get_spec(config.language).display_name
    print(
        f"{name} / {config.condition or config.split.value}: {len(results)} utterances, "
        f"WER {metrics['wer']:.2%}, CER {metrics['cer']:.2%} ({elapsed:.0f} s) -> {summary_path}"
    )


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _compare(args: argparse.Namespace) -> int:
    from polyglotspeech.eval import compare
    from polyglotspeech.eval.errors import compare_errors

    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    try:
        baseline, candidate = compare.load_run(args.baseline), compare.load_run(args.candidate)
        wer = compare.compare_error_rates(baseline, candidate, "words")
        cer = compare.compare_error_rates(baseline, candidate, "chars")
        blocks = compare.block_sensitivity(baseline, candidate)
        differences = compare.environment_differences(baseline, candidate)
        long_audio = compare.long_audio_difference(baseline, candidate)
        if differences and args.require_same_environment:
            raise compare.ComparisonError(f"The environments differ: {differences}")
    except compare.ComparisonError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR
    robust = all(result.conclusion == wer.conclusion for result in blocks.values())
    report = {
        "baseline": baseline.summary["config"],
        "candidate": candidate.summary["config"],
        "environment_differences": differences,
        "long_audio_difference": long_audio,
        "bootstrap": {
            "replicates": compare.REPLICATES,
            "confidence": compare.CONFIDENCE,
            "seed": compare.SEED,
        },
        "wer": asdict(wer),
        "cer": asdict(cer),
        "wer_by_block_segments": {str(size): asdict(result) for size, result in blocks.items()},
        "conclusion_robust_to_block_length": robust if blocks else None,
        "errors": compare_errors(baseline, candidate),
    }
    _write_json(args.output, report)
    for name, result in (("WER", wer), ("CER", cer)):
        change = result.difference
        print(
            f"{name} {result.baseline.estimate:.2%} -> {result.candidate.estimate:.2%}, "
            f"difference {change.estimate * 100:+.2f} points "
            f"(95% CI {change.low * 100:+.2f} to {change.high * 100:+.2f}): {result.conclusion}"
        )
    print(f"{wer.clusters} independent groups in {wer.strata} strata")
    for size, result in blocks.items():
        change = result.difference
        print(
            f"blocks of {size} segments: 95% CI {change.low * 100:+.2f} to "
            f"{change.high * 100:+.2f}: {result.conclusion}"
        )
    if not robust:
        print("note: the conclusion depends on the block length, so it is not robust")
    if differences:
        print(f"note: the environments differ in {', '.join(differences)}")
    if long_audio:
        print(
            "note: audio over 30 s is handled differently, which concerns "
            f"{long_audio['recordings']} recordings"
        )
    return EXIT_OK


def _judge(args: argparse.Namespace) -> int:
    from polyglotspeech.eval import robust_choice
    from polyglotspeech.eval.compare import ComparisonError, load_run

    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if len(args.baseline) != len(args.candidate):
        print("error: give as many --candidate as --baseline runs", file=sys.stderr)
        return EXIT_USAGE_ERROR
    max_loss = robust_choice.MAX_LOSS_CLEAN if args.clean else robust_choice.MAX_LOSS_DIFFICULT
    try:
        runs = {
            baseline.name: (load_run(baseline), load_run(candidate))
            for baseline, candidate in zip(args.baseline, args.candidate, strict=True)
        }
        if len(runs) != len(args.baseline):
            raise ComparisonError("Two runs have the same directory name")
        report = robust_choice.judge(runs, max_loss, capped=not args.clean)
    except ComparisonError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR
    _write_json(args.output, report)
    change = report["difference"]
    low, high = change["interval_95"]
    print(
        f"{report['decided_on']}: difference {change['estimate'] * 100:+.2f} points "
        f"(95% CI {low * 100:+.2f} to {high * 100:+.2f}), limit {max_loss * 100:g}: "
        f"{report['verdict']}"
    )
    return EXIT_OK


def _confidence(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.compare import ComparisonError, load_run
    from polyglotspeech.eval.flags import confidence_value

    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    try:
        report = confidence_value([load_run(directory) for directory in args.runs])
    except (ComparisonError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR
    _write_json(args.output, {"runs": [str(directory) for directory in args.runs], **report})
    bad = report["bad_texts"]
    print(
        f"bad texts found: {bad['checks']:.0%} by checks, {bad['with_confidence']:.0%} with the "
        f"confidence, of {bad['texts']}: {report['conclusion']}"
    )
    return EXIT_OK


def _detect_language(args: argparse.Namespace) -> int:
    from polyglotspeech.data.conversations import SHORT_SECONDS
    from polyglotspeech.eval.language_check import check_language
    from polyglotspeech.eval.run import environment_info

    extra = _EXTRA_DATASETS.get(args.dataset)
    if extra and args.lang is not extra.language:
        print(
            f"error: --dataset {args.dataset} supports only --lang {extra.language.value}",
            file=sys.stderr,
        )
        return EXIT_USAGE_ERROR
    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if not _conditions_allowed(args):
        return EXIT_USAGE_ERROR
    detector = cast(
        CTranslate2Transcriber,
        _load_transcriber(args.device, None, MODELS[args.model], None, CTRANSLATE2),
    )
    recordings: Iterable[Any] = (
        extra.samples(args.limit)
        if extra
        else iter_samples(download_split(args.lang, Split.VALIDATION), args.lang, limit=args.limit)
    )
    recordings = (s for s in recordings if s.duration_seconds >= SHORT_SECONDS)
    conditions = {
        name: check_language(
            detector.language_probabilities, (sample.audio for sample in samples), args.lang
        )
        for name, samples in _in_conditions(recordings, args.condition)
    }
    report = {
        "model": asdict(detector.model),
        "dataset": args.dataset,
        "conditions": conditions,
        "environment": environment_info(detector.device, _device_name(detector.device)),
    }
    _write_json(args.output, report)
    for name, result in conditions.items():
        noticed = ", ".join(f"{key} {share:.1%}" for key, share in result["noticed"].items())
        print(
            f"{args.lang} {name}: false alarms {result['false_alarms']:.1%}; "
            f"noticed when selected: {noticed}"
        )
    return EXIT_OK


def _bench(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.bench import measure_speed
    from polyglotspeech.eval.run import environment_info

    if not _is_usable(Choice(args.model, args.engine), args.lang):
        return EXIT_USAGE_ERROR
    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    transcriber = _load_transcriber(
        args.device, args.adapter, MODELS[args.model], args.precision, args.engine
    )
    path = download_split(args.lang, Split.VALIDATION)
    audios = [sample.audio for sample in iter_samples(path, args.lang, limit=args.limit)]
    speed = measure_speed(transcriber, audios, args.lang, args.batch_size, args.repeats)
    device = transcriber.device
    report = {
        "model": asdict(transcriber.model),
        "adapter": asdict(args.adapter) if args.adapter else None,
        "language": args.lang.value,
        "decoding": asdict(transcriber.decoding),
        "precision": transcriber.precision,
        "engine": args.engine,
        "speed": speed,
        "peak_gpu_memory_gb": _peak_gpu_memory_gb(device),
        "environment": environment_info(device, _device_name(device)),
    }
    _write_json(args.output, report)
    latency = speed["batch_latency_seconds"]
    print(
        f"Real-time factor {speed['real_time_factor']:.4f}, batch latency "
        f"p50 {latency['p50']:.3f} s, p95 {latency['p95']:.3f} s (batch size {args.batch_size})"
    )
    return EXIT_OK


def _describe_route(
    route: dict[Language, Choice], models: dict[Choice, Transcriber]
) -> dict[str, Any]:
    return {
        "route": {language.value: str(choice) for language, choice in route.items()},
        "models": {str(choice): asdict(model.model) for choice, model in models.items()},
        "precision": {str(choice): model.precision for choice, model in models.items()},
    }


def _memory(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.run import environment_info

    route = _usable_route(args)
    if route is None:
        return EXIT_USAGE_ERROR

    # The longest utterances need the most memory. Only those are kept in memory themselves.
    audios = {}
    for language in route:
        samples = iter_samples(download_split(language, Split.VALIDATION), language)
        audios[language] = heapq.nlargest(args.limit, (s.audio for s in samples), key=len)

    # Every model stays loaded, as in a running service.
    models = {
        choice: _load_transcriber(args.device, None, choice.model, None, choice.engine)
        for choice in dict.fromkeys(route.values())
    }
    device = next(iter(models.values())).device
    loaded = _gpu_memory_gb(device)
    for language, choice in route.items():
        for audio in audios[language]:
            models[choice].transcribe([audio], language)

    report = {
        **_describe_route(route, models),
        "batch_size": 1,
        "utterances": {language.value: len(clips) for language, clips in audios.items()},
        "longest_seconds": {
            language.value: len(clips[0]) / WHISPER_SAMPLE_RATE
            for language, clips in audios.items()
        },
        "gpu_memory_after_loading_gb": loaded,
        "gpu_memory_gb": _gpu_memory_gb(device),
        "peak_host_memory_gb": _peak_host_memory_gb(),
        "environment": environment_info(device, _device_name(device)),
    }
    _write_json(args.output, report)
    print(f"{' + '.join(map(str, models))}: GPU {report['gpu_memory_gb']}")
    print(f"peak main memory: {report['peak_host_memory_gb']} GB")
    return EXIT_OK


def _system(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.run import environment_info
    from polyglotspeech.eval.system import (
        Request,
        alternate,
        choose_by_length,
        serve,
        summarize_waiting,
    )
    from polyglotspeech.pipeline import SileroDetector, SpeechPipeline

    route = _usable_route(args)
    if route is None:
        return EXIT_USAGE_ERROR
    groups = []
    for language in route:
        audios = [
            sample.audio
            for sample in iter_samples(download_split(language, Split.VALIDATION), language)
            if sample.duration_seconds <= _PIECE_SECONDS
        ]
        chosen = choose_by_length([a.size / WHISPER_SAMPLE_RATE for a in audios], args.limit)
        groups.append([Request.from_audio(audios[index], language) for index in chosen])

    # Cold start: files are already on the disk, but nothing is in memory.
    load_seconds = {}
    models = {}
    for choice in dict.fromkeys(route.values()):
        started = time.perf_counter()
        models[choice] = _load_transcriber(args.device, None, choice.model, None, choice.engine)
        load_seconds[str(choice)] = time.perf_counter() - started
    started = time.perf_counter()
    detector = SileroDetector.load()
    load_seconds["voice detection"] = time.perf_counter() - started
    device = next(iter(models.values())).device
    router = LanguageRouter({language: models[choice] for language, choice in route.items()})
    pipeline = SpeechPipeline(router, detector)

    # The first request of a language is slow. It is reported, and not part of the other figures.
    first = summarize_waiting(serve(pipeline, [group[0] for group in groups], users=1))
    requests = alternate(groups)
    waiting = {
        str(users): summarize_waiting(
            serve(pipeline, requests, users, args.repeats if users == 1 else 1)
        )
        for users in args.users
    }
    report = {
        **_describe_route(route, models),
        "recordings": {
            language.value: len(group) for language, group in zip(route, groups, strict=True)
        },
        "load_seconds": load_seconds,
        "first_request_seconds": {language: value["max"] for language, value in first.items()},
        "waiting_by_users": waiting,
        "gpu_memory_gb": _gpu_memory_gb(device),
        "peak_host_memory_gb": _peak_host_memory_gb(),
        "environment": environment_info(device, _device_name(device)),
    }
    _write_json(args.output, report)
    for users, languages in waiting.items():
        for code, value in languages.items():
            print(f"{users} users, {code}: p50 {value['p50']:.2f} s, p95 {value['p95']:.2f} s")
    return EXIT_OK


def _wrong_language(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.run import environment_info
    from polyglotspeech.eval.system import Request, wrong_language_report
    from polyglotspeech.pipeline import SileroDetector, SpeechPipeline

    route = _usable_route(args)
    if route is None:
        return EXIT_USAGE_ERROR
    if len(route) != 1 or args.spoken in route:
        print("error: give one --route, for another language than --spoken", file=sys.stderr)
        return EXIT_USAGE_ERROR
    ((selected, choice),) = route.items()

    def recordings(language: Language) -> list[bytes]:
        samples = iter_samples(
            download_split(language, Split.VALIDATION), language, limit=args.limit
        )
        return [Request.from_audio(sample.audio, language).recording for sample in samples]

    right, wrong = recordings(selected), recordings(args.spoken)
    transcriber = _load_transcriber(args.device, None, choice.model, None, choice.engine)
    pipeline = SpeechPipeline(transcriber, SileroDetector.load())
    result = wrong_language_report(pipeline, selected, right, wrong)
    device = transcriber.device
    report = {
        **_describe_route(route, {choice: transcriber}),
        "spoken": args.spoken.value,
        **result,
        "environment": environment_info(device, _device_name(device)),
    }
    _write_json(args.output, report)
    for name in ("right", "wrong"):
        group = result[name]
        print(
            f"{name} language: warnings for {group['clips_with_warning']} of {group['clips']} "
            f"clips, median confidence {group['median_confidence']}"
        )
    return EXIT_OK


def _microphone(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.microphone import compare_devices, numbers, transcribe_takes
    from polyglotspeech.eval.run import environment_info

    route = _usable_route(args)
    if route is None:
        return EXIT_USAGE_ERROR
    if args.texts.exists():
        print(f"error: {args.texts} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    takes = load_session(args.recordings)
    # A first trial has one language, and the models of the others are several gigabytes.
    if spoken := {take.language for take in takes if take.language}:
        route = {language: choice for language, choice in route.items() if language in spoken}
    if not route:
        print("error: no --route for the languages of the recordings", file=sys.stderr)
        return EXIT_USAGE_ERROR
    models = {
        choice: _load_transcriber(args.device, None, choice.model, None, choice.engine)
        for choice in dict.fromkeys(route.values())
    }
    router = LanguageRouter({language: models[choice] for language, choice in route.items()})
    recognizers: dict[str, Recognizer] = {"none": router}
    for mode in _DETECTION_MODES:
        recognizers[mode] = _speech_only(router, mode)
    rows = transcribe_takes(takes, recognizers, list(route))
    device = next(iter(models.values())).device
    result = numbers(rows)
    args.texts.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    args.texts.write_text("".join(lines), encoding="utf-8")
    _write_json(
        args.output,
        {
            **_describe_route(route, models),
            "results": result,
            "same_moment": compare_devices(rows),
            "environment": environment_info(device, _device_name(device)),
        },
    )
    print(f"{len(takes)} recordings, {len(rows)} transcripts. No text is shown here.")
    return EXIT_OK


def _codespace_hosts(port: int) -> list[str]:
    """The private address that GitHub gives to a port of a codespace."""
    name = os.environ.get("CODESPACE_NAME")
    domain = os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN")
    return [f"{name}-{port}.{domain}"] if name and domain else []


def _serve(args: argparse.Namespace) -> int:
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        LiveText,
        SileroDetector,
        SoundCheck,
        SpeechPipeline,
    )
    from polyglotspeech.web.server import LOCAL_HOSTS, TranscriptionServer

    route = _usable_route(args)
    if route is None:
        return EXIT_USAGE_ERROR
    address = (args.host, args.port)
    try:
        socket.create_server(address).close()  # before some minutes of loading
    except OSError as error:
        print(f"error: cannot listen on {args.host}:{args.port}: {error.strerror}", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if args.host not in LOCAL_HOSTS:
        print(
            "warning: others can reach this address. The product has no login and no encryption.",
            file=sys.stderr,
        )
    try:
        if args.live and not _allows_live_text(args, route):
            return EXIT_USAGE_ERROR
        models = {
            choice: _load_transcriber(args.device, None, choice.model, None, choice.engine)
            for choice in dict.fromkeys(route.values())
        }
    except (OSError, ImportError) as error:
        print(f"error: a model cannot be loaded: {error}", file=sys.stderr)
        print("The first start needs the internet and about 10 GB of disk.", file=sys.stderr)
        return EXIT_DATA_ERROR
    router = LanguageRouter({language: models[choice] for language, choice in route.items()})
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    sound_check = None
    if args.sound_check:
        settings = replace(settings, confirm_languages=tuple(args.sound_check))
        sound_check = SoundCheck.load()
    detector = SileroDetector.load(settings)
    pipeline = SpeechPipeline(router, detector, sound_check=sound_check)
    live_text = None
    if args.live:
        gate = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.GATE])
        live_text = LiveText(router, gate)
    names = {language: choice.model.repo_id for language, choice in route.items()}
    hosts = [*args.allow_host, *_codespace_hosts(args.port)]
    with TranscriptionServer(
        address, pipeline, list(route), models=names, hosts=hosts, live_text=live_text
    ) as server:
        signal.signal(signal.SIGTERM, signal.default_int_handler)  # what a container sends
        print(f"Ready: http://{args.host}:{server.server_port}/  (Ctrl+C stops it)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped")
    return EXIT_OK


def _nonspeech(args: argparse.Namespace) -> int:
    from polyglotspeech.eval.robustness import (
        non_speech_clips,
        recorded_clips,
        transcribe_non_speech,
    )
    from polyglotspeech.eval.run import environment_info

    if args.output.exists():
        print(f"error: {args.output} already exists", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if not _is_usable(Choice(args.model, args.engine)):
        return EXIT_USAGE_ERROR
    transcriber = _load_transcriber(
        args.device, args.adapter, MODELS[args.model], args.precision, args.engine
    )
    clips = non_speech_clips()
    if args.recorded:
        clips += recorded_clips(load_acoustics())
    recognizer: Recognizer = transcriber
    if args.voice_detection:
        recognizer = _speech_only(transcriber, args.detection_mode)
    languages = {
        lang.value: transcribe_non_speech(recognizer, clips, lang)
        for lang in _supported_languages(args.model)
    }
    device = transcriber.device
    report = {
        "model": asdict(transcriber.model),
        "adapter": asdict(args.adapter) if args.adapter else None,
        "decoding": asdict(transcriber.decoding),
        "precision": transcriber.precision,
        "engine": args.engine,
        "voice_detection": args.voice_detection,
        "detection_mode": args.detection_mode if args.voice_detection else None,
        "languages": languages,
        "environment": environment_info(device, _device_name(device)),
    }
    _write_json(args.output, report)
    for language, result in languages.items():
        print(
            f"{language}: text for {result['clips_with_text']} of {result['clips']} clips "
            f"without speech, {result['invented_words']} words"
        )
    return EXIT_OK


def _transcribe(args: argparse.Namespace) -> int:
    from polyglotspeech.pipeline import (
        DEFAULT_LIMITS,
        AudioError,
        SileroDetector,
        SpeechPipeline,
        read_recording,
    )

    if not _is_usable(Choice(args.model, args.engine), args.lang):
        return EXIT_USAGE_ERROR
    try:
        # One byte more than allowed is enough to refuse a file without reading all of it.
        with args.file.open("rb") as file:
            recording = file.read(DEFAULT_LIMITS.max_bytes + 1)
        read_recording(recording)  # refuse a bad file before loading a large model
    except (OSError, AudioError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR
    transcriber = _load_transcriber(
        args.device, args.adapter, MODELS[args.model], args.precision, args.engine
    )
    result = SpeechPipeline(transcriber, SileroDetector.load()).transcribe(recording, args.lang)
    if args.json:
        report = asdict(result) | {
            "speech_found": result.speech_found,
            "total_seconds": result.total_seconds,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return EXIT_OK
    if not result.speech_found:
        print("No speech detected", file=sys.stderr)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(result.text)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if "adapter" in args:
        try:
            args.adapter = _adapter(args)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.command == "transcribe":
            return _transcribe(args)
        if args.command == "eval":
            return _evaluate(args)
        if args.command == "compare":
            return _compare(args)
        if args.command == "judge":
            return _judge(args)
        if args.command == "confidence":
            return _confidence(args)
        if args.command == "detect-language":
            return _detect_language(args)
        if args.command == "bench":
            return _bench(args)
        if args.command == "nonspeech":
            return _nonspeech(args)
        if args.command == "memory":
            return _memory(args)
        if args.command == "system":
            return _system(args)
        if args.command == "wrong-language":
            return _wrong_language(args)
        if args.command == "microphone":
            return _microphone(args)
        if args.command == "serve":
            return _serve(args)
        if args.command == "train":
            return _train(args)
        return _data_info(args.lang, args.split, args.decode)
    except FleursFormatError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
