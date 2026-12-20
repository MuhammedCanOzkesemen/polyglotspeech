"""Command-line interface.

Usage examples::

    polyglotspeech data info --lang pl --split validation
    polyglotspeech data info --lang tr --split test --decode 20
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from polyglotspeech import __version__
from polyglotspeech.data import (
    FLEURS_REVISION,
    FleursFormatError,
    Split,
    compute_split_stats,
    download_split,
    iter_samples,
)
from polyglotspeech.languages import Language, get_spec, parse_language

EXIT_OK = 0
EXIT_DATA_ERROR = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polyglotspeech", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress messages")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="dataset commands")
    data_commands = data.add_subparsers(dest="data_command", required=True)

    info = data_commands.add_parser("info", help="download a FLEURS split and summarise it")
    info.add_argument(
        "--lang",
        type=parse_language,
        required=True,
        metavar="{" + ",".join(lang.value for lang in Language) + "}",
        help="language code",
    )
    info.add_argument("--split", type=Split, choices=list(Split), required=True)
    info.add_argument(
        "--decode",
        type=_positive_int,
        default=None,
        metavar="N",
        help="also decode the first N utterances to verify the audio",
    )
    return parser


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return a process exit code."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return _data_info(args.lang, args.split, args.decode)
    except FleursFormatError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
