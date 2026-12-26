"""Which check finds the wrong labels of the 2B model, without removing what Nano has to learn?

Rule: docs/nano-finetuning-preparation.md, section 3. No evaluation set is read. Texts stay in the
artifact of the run.

    python scripts/label_study.py run SENTENCES.jsonl PART PARTS ROWS.jsonl
    python scripts/label_study.py whisper SENTENCES.jsonl PART PARTS ROWS.jsonl
    python scripts/label_study.py compare FOLDER OUT.json
"""

from __future__ import annotations

import gc
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

Row = dict[str, Any]
Check = Callable[[Row], bool]
SEED = 27
SHORTEST, OTHERS, FLEURS_COUNT, VIDEO_COUNT = 120, 80, 100, 180


def differs(first: str, second: str) -> float:
    """Word errors of the second text, as a share of the longer one."""
    return errors(first, second) / max(1, len(first.split()), len(second.split()))


def errors(said: str, written: str) -> int:
    row = list(range(len(written.split()) + 1))
    for number, left in enumerate(said.split(), start=1):
        above, row[0] = row[0], number
        for place, right in enumerate(written.split(), start=1):
            above, row[place] = (
                row[place],
                min(row[place] + 1, row[place - 1] + 1, above + (left != right)),
            )
    return row[-1]


def _sure(least: float) -> Check:
    return lambda row: bool(row["confidence"] >= least)


def _near(most: float) -> Check:
    return lambda row: differs(row["label"], row["whisper"]) <= most


def _steady(row: Row) -> bool:
    return bool(row["label"] == row["again"])


CHECKS: dict[str, Check] = {
    "none": lambda _: True,
    "Whisper at most 50% different": _near(0.5),
    "Whisper at most 20% different": _near(0.2),
    "Whisper the same": _near(0.0),
    "confidence 0.85": _sure(0.85),
    "confidence 0.90": _sure(0.90),
    "confidence 0.95": _sure(0.95),
    "two preparations the same": _steady,
    "Whisper 20% and confidence 0.90": lambda r: _near(0.2)(r) and _sure(0.90)(r),
    "Whisper 20% and two preparations": lambda r: _near(0.2)(r) and _steady(r),
    "Whisper the same, or two preparations and confidence 0.95": lambda r: (
        _near(0.0)(r) or (_steady(r) and _sure(0.95)(r))
    ),
}
PRESENT = "Whisper at most 50% different"


def judged(rows: list[Row], check: Check) -> Row:
    """What stays, and how much of it is wrong. An empty label is never kept."""
    kept = [row for row in rows if row["label"] and check(row)]
    words = sum(len(row["said"].split()) for row in rows)
    stays = sum(len(row["said"].split()) for row in kept)
    wrong = sum(errors(row["said"], row["label"]) for row in kept)
    teaches = [r for r in rows if r["label"] == r["said"] != r["nano"]]
    harmful = [r for r in kept if errors(r["said"], r["label"]) > errors(r["said"], r["nano"])]
    return {
        "kept_recordings": len(kept),
        "kept_words": round(stays / words, 3),
        "wrong_words": round(wrong / max(1, stays), 4),
        "useful_labels": len(teaches),
        "kept_useful": round(sum(map(check, teaches)) / max(1, len(teaches)), 3),
        "worse_than_nano": len(harmful),
    }


def choose(table: dict[str, Row], confirm: dict[str, Row]) -> str:
    """The rule of the document."""
    allowed = {
        name: row
        for name, row in table.items()
        if row["kept_words"] >= 0.6 and row["kept_useful"] >= 0.6
    }
    if not allowed:
        return PRESENT
    best = min(allowed, key=lambda name: (allowed[name]["wrong_words"], -table[name]["kept_words"]))
    better = table[best]["wrong_words"] <= 0.75 * table[PRESENT]["wrong_words"]
    confirmed = confirm[best]["wrong_words"] < confirm[PRESENT]["wrong_words"]
    return best if better and confirmed else PRESENT


def _recordings(listing: Path) -> list[Row]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    from polish_training_data import COMMANDS, VOXPOPULI

    from polyglotspeech.data import FLEURS_REPO_ID, FLEURS_REVISION
    from polyglotspeech.data.videos import read_texts, useful, with_sound
    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    limits = AudioLimits(max_seconds=60)
    listed = [json.loads(line) for line in listing.read_text("utf-8").splitlines()]
    pool = [r for r in listed if r["set"] == "train"]
    rng = np.random.default_rng(SEED)
    # One file of parliament is enough, and saves the download of the others.
    speeches = [r for r in pool if r["source"] == "parliament" and "-00000-of" in r["file"]]
    speeches.sort(key=lambda r: (r["seconds"], r["row"]))
    rest = speeches[SHORTEST:]
    speeches = speeches[:SHORTEST] + [rest[n] for n in sorted(rng.permutation(len(rest))[:OTHERS])]
    fleurs = [r for r in pool if r["source"] == "sentences"]
    fleurs = [fleurs[n] for n in sorted(rng.permutation(len(fleurs))[:FLEURS_COUNT])]
    found: list[Row] = []
    files = HfFileSystem()
    for name, chosen, (repository, revision) in (
        ("parliament", speeches, VOXPOPULI),
        ("sentences", fleurs, (FLEURS_REPO_ID, FLEURS_REVISION)),
    ):
        wanted = {r["row"]: r for r in chosen}
        with files.open(f"datasets/{repository}@{revision}/{chosen[0]['file']}", "rb") as stream:
            file, start = pq.ParquetFile(stream), 0
            for group in range(file.num_row_groups):
                size = file.metadata.row_group(group).num_rows
                places = [n for n in wanted if start <= n < start + size]
                if places:
                    sounds = file.read_row_group(group, columns=["audio"])["audio"]
                    for n in places:
                        audio = read_recording(sounds[n - start].as_py()["bytes"], limits)
                        found.append(
                            {"set": name, "name": f"{name}-{n}", "said": wanted[n]["text"]}
                            | {"audio": audio}
                        )
                start += size
    repository, revision = COMMANDS
    path = hf_hub_download(
        repository,
        "pl-PL/train_115-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    for n, row in enumerate(pq.read_table(path, columns=["audio", "utt"]).to_pylist()):
        audio = read_recording(row["audio"]["bytes"], limits)
        found.append({"set": "commands", "name": f"command-{n}"})
        found[-1] |= {"said": row["utt"], "audio": audio}
    for row in with_sound(useful(read_texts(files), per_video=2)[:VIDEO_COUNT], files):
        name = f"video-{row['file'][-12:-8]}-{row['row']}"
        found.append({"set": "videos", "name": name, "said": row["text"], "audio": row["audio"]})
    return [row for row in found if row["audio"].size <= 30 * 16_000]


def run(listing: Path, part: int, parts: int, output: Path) -> None:
    from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
    from polyglotspeech.asr.confidence import join_hypotheses
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import DETECTION_SETTINGS, DetectionMode, SileroDetector
    from polyglotspeech.pipeline.speech import at_level, find_speech
    from polyglotspeech.text import normalize
    from polyglotspeech.train.cohere import NANO

    polish = Language.POLISH
    settings = replace(DETECTION_SETTINGS[DetectionMode.ANSWERS], short_seconds=60.0)
    detector = SileroDetector.load(settings)
    rows = _recordings(listing)[part::parts]
    for row in rows:
        row["said"] = normalize(row["said"], polish)
        audio = at_level(row["audio"], -20.0)
        row["clips"] = [audio[p.start : p.end] for p in find_speech(detector, audio)]

    def texts(model: Any) -> list[Any]:
        found = []
        for row in rows:
            heard = model.recognize(row["clips"], polish) if row["clips"] else []
            found.append(join_hypotheses(heard))
        return found

    teacher = CohereTranscriber.from_pretrained(COHERE_MODELS["cohere-transcribe-2"], "cpu")
    for row, heard in zip(rows, texts(teacher), strict=True):
        row["label"], row["confidence"] = normalize(heard.text, polish), heard.confidence or 0.0
        # The second preparation: the whole recording as it is.
        row["again"] = normalize(teacher.transcribe([row["audio"]], polish)[0], polish)
    del teacher
    gc.collect()
    nano = CohereTranscriber.from_pretrained(NANO, "cpu")
    for row, heard in zip(rows, texts(nano), strict=True):
        row["nano"] = normalize(heard.text, polish)
    for row in rows:
        del row["audio"], row["clips"]
    _write_rows(output, rows)


def add_whisper(listing: Path, part: int, parts: int, output: Path) -> None:
    """The second opinion. A process of its own: with the other models it needs over 16 GB."""
    from polyglotspeech.asr.engines import CTRANSLATE2, load_engine
    from polyglotspeech.asr.whisper import WHISPER_MODELS
    from polyglotspeech.languages import Language
    from polyglotspeech.text import normalize

    polish = Language.POLISH
    rows = [json.loads(line) for line in output.read_text("utf-8").splitlines()]
    model = load_engine(CTRANSLATE2, WHISPER_MODELS["large-v3"], "cpu")
    for row, recording in zip(rows, _recordings(listing)[part::parts], strict=True):
        if row["name"] != recording["name"]:
            raise AssertionError("The recordings are not the same")
        if row["set"] == "videos":
            row["whisper"] = row["said"]  # these texts are Whisper large-v3 already
        else:
            row["whisper"] = normalize(model.transcribe([recording["audio"]], polish)[0], polish)
    _write_rows(output, rows)


def _write_rows(output: Path, rows: list[Row]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def compare(folder: Path, output: Path) -> None:
    rows = [
        json.loads(line)
        for path in sorted(folder.rglob("*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]
    groups = {
        "choose": ("parliament", "sentences"),
        "parliament": ("parliament",),
        "sentences": ("sentences",),
        "commands": ("commands",),
    }
    result: Row = {}
    for name, members in groups.items():
        chosen = [row for row in rows if row["set"] in members and row["said"]]
        result[name] = {label: judged(chosen, check) for label, check in CHECKS.items()}
        result[name]["recordings"] = len(chosen)
        # Where a person wrote the text, only labels that say the same can be used.
        result[name]["label_is_the_human_text"] = sum(r["label"] == r["said"] for r in chosen)
    videos = [row for row in rows if row["set"] == "videos"]
    result["videos_kept"] = {
        label: round(sum(bool(r["label"]) and check(r) for r in videos) / max(1, len(videos)), 3)
        for label, check in CHECKS.items()
    }
    result["videos_kept"]["recordings"] = len(videos)
    tables = [{name: result[key][name] for name in CHECKS} for key in ("choose", "commands")]
    result["chosen"] = choose(*tables)
    print("RESULT", json.dumps(result))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task in ("run", "whisper"):
        {"run": run, "whisper": add_whisper}[task](
            Path(rest[0]), int(rest[1]), int(rest[2]), Path(rest[3])
        )
    else:
        compare(Path(rest[0]), Path(rest[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
