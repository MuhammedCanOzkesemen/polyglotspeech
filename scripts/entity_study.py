"""Which tagger finds names, places and dates in spoken Polish and English?

Plan and limits: docs/entities-plan.md. Settings are chosen on the first half of the speakers and
on correct texts. The second half is transcribed and reported once.

    python scripts/entity_study.py choose pl|en MODEL CHOICE.json
    python scripts/entity_study.py transcribe pl|en PART PARTS TRANSCRIPTS.jsonl [--trial N]
    python scripts/entity_study.py report pl|en CHOICES TRANSCRIPTS RESULT.json [--trial]

MODEL is "words" (a list of what was marked before), "herbert" (pl), "bert" (en) or "gliner".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from polyglotspeech.data.commands import download_commands, iter_commands
from polyglotspeech.data.slurp import (
    SLURP_AUDIO,
    SLURP_AUDIO_MD5,
    SLURP_TEXTS,
    read_slurp,
)
from polyglotspeech.entities import GLINER_SETTINGS, EntityKind, GlinerTagger
from polyglotspeech.eval.entities import (
    KINDS,
    MAIN_KINDS,
    Count,
    Marked,
    Mention,
    WordList,
    by_speaker,
    count,
    f1_interval,
    first_half,
    loss,
    read_marks,
    to_mention,
)
from polyglotspeech.languages import Language
from polyglotspeech.text import normalize

MODELS = {
    "herbert": ("pczarnik/herbert-base-ner", "8770e1d2b8c273e4dababfaa7d30a7443005ff70"),
    "bert": ("dslim/bert-base-NER-uncased", "301540b48433e31000058882c971ddd7bc726547"),
    "gliner": ("fastino/gliner2-multi-v1", "ce747d79a8e362d3dee0b0b26d1201f7f1a8615a"),
}
CANDIDATES = {"pl": ("words", "herbert", "gliner"), "en": ("words", "bert", "gliner")}
NAMES = {"PER": "person", "LOC": "place", "ORG": "organisation"}
LABELS: dict[str, dict[str, Any]] = {
    "english": {
        "person": "person",
        "location": "place",
        "date": "date",
        "time": "time",
        "company": "organisation",
    },
    "polish": {
        "osoba": "person",
        "miejsce": "place",
        "data": "date",
        "godzina": "time",
        "firma": "organisation",
    },
    "described": {
        "person": "person",
        "place": "place",
        "date": "date",
        "time": "time",
        "business": "organisation",
    },
}
DESCRIPTIONS = {
    "person": "name of a person",
    "place": "city, country, street or another place",
    "date": "a day, weekday, month or year, also relative like tomorrow or next week",
    "time": "time of the day or a duration",
    "business": "name of a shop, restaurant or company",
}
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
Scored = tuple[Mention, float]
Sentence = tuple[str, str, Marked]  # name of the recording, speaker, marks


def fetch(address: str) -> Any:
    """One of the fixed https addresses of SLURP."""
    return urllib.request.urlopen(address, timeout=60)  # noqa: S310


def sentences(language: Language) -> list[Sentence]:
    if language is Language.POLISH:
        import pyarrow.parquet as pq

        found, columns = [], ["annot_utt", "speaker_id", "is_validated"]
        for part, path in enumerate(download_commands()):
            for number, row in enumerate(pq.read_table(path, columns=columns).to_pylist()):
                if row["is_validated"]:
                    marks = read_marks(row["annot_utt"], language)
                    found.append((f"{part}-{number}", row["speaker_id"], marks))
        return found
    with fetch(f"{SLURP_TEXTS}/devel.jsonl") as file:
        lines = file.read().decode().splitlines()
    with fetch(f"{SLURP_TEXTS}/metadata.json") as file:
        metadata = json.load(file)
    return [
        (command.recording, command.speaker_id, read_marks(command.marked, language))
        for command in read_slurp(lines, metadata)
    ]


def halves(found: list[Sentence]) -> tuple[list[Sentence], list[Sentence]]:
    chosen = first_half(speaker for _, speaker, _ in found)
    return [s for s in found if s[1] in chosen], [s for s in found if s[1] not in chosen]


def token_tagger(name: str, language: Language) -> Callable[[str], list[Scored]]:
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    repository, revision = MODELS[name]
    model = AutoModelForTokenClassification.from_pretrained(
        repository, revision=revision, use_safetensors=True
    )
    tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
    tag = pipeline(
        "token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="max"
    )

    def find(text: str) -> list[Scored]:
        found = []
        for item in tag(text):
            if kind := NAMES.get(item["entity_group"]):
                words = text[item["start"] : item["end"]]
                found.append((to_mention(kind, words, language), float(item["score"])))
        return found

    return find


def gliner_tagger(labels: str, language: Language) -> Callable[[str], list[Scored]]:
    from gliner2 import AutoExtractor  # installed for this measurement only

    repository, revision = MODELS["gliner"]
    model = AutoExtractor.from_pretrained(snapshot_download(repository, revision=revision))
    kinds = LABELS[labels]
    wanted = DESCRIPTIONS if labels == "described" else list(kinds)

    def find(text: str) -> list[Scored]:
        answer = model.extract_entities(
            text,
            wanted,
            threshold=min(THRESHOLDS),
            include_confidence=True,
            include_spans=True,
        )
        return [
            (to_mention(kinds[label], item["text"], language), float(item["confidence"]))
            for label, items in answer["entities"].items()
            for item in items
        ]

    return find


def product_tagger(chosen: dict[str, Any], language: Language) -> Callable[[str], list[Scored]]:
    """The module that a user would switch on, if it has the settings that were chosen."""
    settings = GLINER_SETTINGS[language]
    labels = {name: EntityKind(kind) for name, kind in LABELS[chosen["labels"]].items()}
    if dict(settings.labels) != labels or settings.threshold != chosen["threshold"]:
        raise ValueError(f"The module has other settings than {chosen}")
    tagger = GlinerTagger.load()

    def find(text: str) -> list[Scored]:
        found = tagger.find(text, language)
        return [(to_mention(e.kind.value, e.text, language), e.score) for e in found]

    return find


def above(finds: Sequence[Sequence[Scored]], threshold: float) -> list[list[Mention]]:
    return [[mention for mention, score in found if score >= threshold] for found in finds]


def total(found: Sequence[Sentence], finds: Sequence[Sequence[Mention]], *kinds: str) -> Count:
    pairs = zip(found, finds, strict=True)
    return sum((count(s[2], mentions, kinds) for s, mentions in pairs), Count())


def describe(value: Count) -> dict[str, Any]:
    numbers = {"precision": value.precision, "recall": value.recall, "f1": value.f1}
    return {name: round(x, 3) for name, x in numbers.items()} | {"marked": value.marked}


def choose(code: str, model: str, output: Path) -> None:
    language = Language(code)
    found = halves(sentences(language))[0]
    texts = [sentence.text for _, _, sentence in found]
    results = []
    begin = time.perf_counter()
    if model == "words":
        # Its own sentences would flatter it: two parts of the speakers judge each other.
        inner = first_half(speaker for _, speaker, _ in found)
        lists = {
            side: WordList([s for _, who, s in found if (who in inner) != side], language)
            for side in (True, False)
        }
        finds = [lists[who in inner].find(s.text) for _, who, s in found]
        results.append(({}, finds))
    else:
        for labels in LABELS if model == "gliner" else (None,):
            if labels == "polish" and language is not Language.POLISH:
                continue
            tag = gliner_tagger(labels, language) if labels else token_tagger(model, language)
            scored = [tag(text) for text in texts]
            setting = {"labels": labels} if labels else {}
            for threshold in THRESHOLDS:
                results.append((setting | {"threshold": threshold}, above(scored, threshold)))
    seconds = time.perf_counter() - begin
    table = [
        {"setting": setting, "main": describe(total(found, finds, *MAIN_KINDS))}
        | {kind: describe(total(found, finds, kind)) for kind in KINDS.values()}
        for setting, finds in results
    ]
    best = max(table, key=lambda row: row["main"]["f1"])
    print("CHOSEN", code, model, json.dumps(best))
    content = {"language": code, "model": model, "best": best, "all": table}
    content |= {"sentences": len(found), "seconds": round(seconds, 1)}
    write(output, content)


def write(output: Path, content: Any) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def slurp_recordings(wanted: set[str]) -> dict[str, bytes]:
    """The files of a 4 GB archive, read as a stream, so that nothing else is stored."""
    digest = hashlib.md5(usedforsecurity=False)  # the checksum that Zenodo publishes
    found: dict[str, bytes] = {}

    class Reader:
        def __init__(self, source: Any) -> None:
            self.source = source

        def read(self, size: int = -1) -> bytes:
            data: bytes = self.source.read(size)
            digest.update(data)
            return data

    with fetch(SLURP_AUDIO) as response:
        reader = Reader(response)
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in wanted:
                    file = archive.extractfile(member)
                    if file is not None:
                        found[name] = file.read()
        while reader.read(1 << 20):
            pass
    if digest.hexdigest() != SLURP_AUDIO_MD5:
        raise ValueError("The archive of SLURP is damaged")
    return found


def transcribe(code: str, part: int, parts: int, output: Path, trial: int | None) -> None:
    """Transcripts of the reference system. They stay in the artifact and out of the repository."""
    from polyglotspeech.asr.cohere import COHERE_MODELS
    from polyglotspeech.asr.engines import TRANSFORMERS
    from polyglotspeech.cli import _load_transcriber
    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    language = Language(code)
    everything = sentences(language)
    first, second = halves(everything)
    chosen = (first[:trial] if trial else second)[part::parts]
    names = {name for name, _, _ in chosen}
    if language is Language.POLISH:
        sounds = (
            (f"{number}-{command.row_index}", command.audio)
            for number, path in enumerate(download_commands())
            for command in iter_commands(path)
        )
    else:
        limits = AudioLimits(max_seconds=60)
        files = slurp_recordings(names)
        sounds = ((name, read_recording(data, limits)) for name, data in files.items())
    spec = COHERE_MODELS["cohere-transcribe-2"]
    model = _load_transcriber(None, None, spec, None, TRANSFORMERS)
    rows = [
        {"name": name, "text": model.transcribe([audio], language)[0]}
        for name, audio in sounds
        if name in names
    ]
    if len(rows) != len(names):
        raise ValueError(f"{len(names) - len(rows)} recordings are missing")
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")
    print(len(rows), "transcripts")


def report(code: str, choices: Path, transcripts: Path, output: Path, trial: bool) -> None:
    language = Language(code)
    first, second = halves(sentences(language))
    texts: dict[str, str] = {}
    for path in sorted(transcripts.rglob(f"{code}-*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            texts[row["name"]] = row["text"]
    found = [s for s in first if s[0] in texts] if trial else second
    pairs = [(speaker, sentence) for _, speaker, sentence in found]
    versions = {
        "A": [sentence.text for _, sentence in pairs],
        "B": [normalize(texts[name], language) for name, _, _ in found],
        "C": [texts[name] for name, _, _ in found],
    }
    counts: dict[str, dict[str, dict[str, Count]]] = {}
    results: dict[str, Any] = {}
    for model in CANDIDATES[code]:
        best = json.loads((choices / f"{code}-{model}.json").read_text("utf-8"))["best"]["setting"]
        if model == "words":
            known = WordList([s for _, _, s in first], language)
            finds = {v: [known.find(text) for text in lines] for v, lines in versions.items()}
        else:
            if model == "gliner":
                tag = product_tagger(best, language)
            else:
                tag = token_tagger(model, language)
            begin = time.perf_counter()
            finds = {
                v: above([tag(text) for text in lines], best["threshold"])
                for v, lines in versions.items()
            }
            best["seconds_per_sentence"] = (time.perf_counter() - begin) / (3 * len(found))
        counts[model] = {
            v: by_speaker(pairs, f, lambda s, m: count(s, m, MAIN_KINDS)) for v, f in finds.items()
        }
        lists = counts["words"]
        reasons: Counter[str] = Counter()
        for number, (_, sentence) in enumerate(pairs):
            said = tuple(normalize(sentence.text, language).split())
            for mention in sentence.mentions:
                if mention.kind not in MAIN_KINDS or mention not in finds["A"][number]:
                    continue
                if mention not in finds["B"][number]:
                    reasons[loss(mention, tuple(versions["B"][number].split()), said)] += 1
        results[model] = {"setting": best, "lost_between_a_and_b": dict(reasons)}
        for v, f in finds.items():
            value = sum(counts[model][v].values(), Count())
            joined = zip(pairs, f, strict=True)
            overlap = [count(s, m, MAIN_KINDS, overlap=True) for (_, s), m in joined]
            results[model][v] = {
                "main": describe(value) | {"interval": f1_interval(counts[model][v])},
                "main_overlap": describe(sum(overlap, Count())),
                "better_than_words": f1_interval(counts[model][v], lists[v]),
            } | {kind: describe(total(found, f, kind)) for kind in KINDS.values()}
        print("RESULT", code, model, json.dumps(results[model]))
    write(output, {"language": code, "trial": trial, "sentences": len(found), "models": results})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    one = tasks.add_parser("choose")
    one.add_argument("language", choices=["pl", "en"])
    one.add_argument("model", choices=["words", *MODELS])
    one.add_argument("output", type=Path)
    two = tasks.add_parser("transcribe")
    two.add_argument("language", choices=["pl", "en"])
    two.add_argument("part", type=int)
    two.add_argument("parts", type=int)
    two.add_argument("output", type=Path)
    two.add_argument("--trial", type=int)
    three = tasks.add_parser("report")
    three.add_argument("language", choices=["pl", "en"])
    three.add_argument("choices", type=Path)
    three.add_argument("transcripts", type=Path)
    three.add_argument("output", type=Path)
    three.add_argument("--trial", action="store_true", help="first half, to try the code")
    args = parser.parse_args()
    if args.task == "choose":
        choose(args.language, args.model, args.output)
    elif args.task == "transcribe":
        transcribe(args.language, args.part, args.parts, args.output, args.trial)
    else:
        report(args.language, args.choices, args.transcripts, args.output, args.trial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
