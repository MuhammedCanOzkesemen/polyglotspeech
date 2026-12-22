"""Where E1 differs from the base model: the numbers quoted in docs/evaluation-results.md.

Reads the stored day 4 transcripts and, from the Hub, the FLEURS training texts (no audio):

    uv run python scripts/analyze_e1_regression.py
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import jiwer
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from polyglotspeech.data import FLEURS_REVISION, Split, parquet_filename
from polyglotspeech.eval.compare import load_run
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

RESULTS = Path(__file__).resolve().parents[1] / "results" / "day4-evaluation-d58fe082f5f4"
SYMBOL_LOOP = re.compile(r"([^\w\s])\1{4,}")
QUOTES = re.compile("[\u201e\u201d]")


def training_texts() -> list[str]:
    """Transcripts of the FLEURS Polish training split, without downloading its audio."""
    name = parquet_filename(Language.POLISH, Split.TRAIN)
    path = f"datasets/google/fleurs@{FLEURS_REVISION}/{name}"
    with HfFileSystem(token=False).open(path) as handle:
        column = pq.ParquetFile(handle).read(columns=["raw_transcription"]).column(0)
    return [str(text) for text in column.to_pylist()]


def errors(utterance: dict[str, Any]) -> int:
    words = utterance["words"]
    return int(words["substitutions"] + words["deletions"] + words["insertions"])


def wrong_words(utterance: dict[str, Any]) -> set[int]:
    """Positions of the reference words that were substituted or deleted."""
    output = jiwer.process_words(
        utterance["reference_normalized"], utterance["hypothesis_normalized"]
    )
    return {
        position
        for chunk in output.alignments[0]
        if chunk.type in {"substitute", "delete"}
        for position in range(chunk.ref_start_idx, chunk.ref_end_idx)
    }


def has_digit(*texts: str) -> bool:
    return any(c.isdigit() for text in texts for c in text)


def report(name: str, pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
    before, after = sum(errors(b) for b, _ in pairs), sum(errors(e) for _, e in pairs)
    words = sum(b["words"]["reference_length"] for b, _ in pairs)
    print(
        f"  {name:<34} {len(pairs):>4} utterances, errors {before} -> {after}, "
        f"WER {before / words:.2%} -> {after / words:.2%} ({(after - before) / words * 100:+.2f})"
    )


def main() -> None:
    texts = training_texts()
    quoted = sum(bool(QUOTES.search(text)) for text in texts)
    print(f"FLEURS training rows with quotation marks: {quoted} of {len(texts)}")
    # Several speakers read each sentence; count every sentence once.
    counts = Counter(w for t in set(texts) for w in normalize(t, Language.POLISH).split())

    for dataset in ("fleurs", "mls"):
        base, e1 = load_run(RESULTS / dataset / "base"), load_run(RESULTS / dataset / "e1")
        pairs = list(zip(base.utterances, e1.utterances, strict=True))
        print(f"\n{dataset}")
        report("all", pairs)
        loops = [p for p in pairs if any(SYMBOL_LOOP.search(u["hypothesis"]) for u in p)]
        if loops:
            report("with a symbol loop", loops)
            report("without a symbol loop", [p for p in pairs if p not in loops])
        digits = [
            p
            for p in pairs
            if has_digit(p[0]["reference_normalized"], *(u["hypothesis_normalized"] for u in p))
        ]
        report("digits in reference or a hypothesis", digits)
        for label, run in (("base", base), ("e1", e1)):
            count = sum(bool(QUOTES.search(u["hypothesis"])) for u in run.utterances)
            print(f"  outputs with quotation marks, {label}: {count}")

        bands: dict[str, list[int]] = {k: [0, 0, 0] for k in ("0", "1-4", "5+")}
        for ours, theirs in pairs:
            wrong = wrong_words(ours), wrong_words(theirs)
            for position, word in enumerate(ours["reference_normalized"].split()):
                seen = counts[word]
                band = bands["0" if seen == 0 else "1-4" if seen < 5 else "5+"]
                band[0] += 1
                band[1] += position in wrong[0]
                band[2] += position in wrong[1]
        for label, (total, before, after) in bands.items():
            print(
                f"  words seen {label:>3} times in training: {total}, substituted or deleted "
                f"{before / total:.1%} -> {after / total:.1%}"
            )


if __name__ == "__main__":
    main()
