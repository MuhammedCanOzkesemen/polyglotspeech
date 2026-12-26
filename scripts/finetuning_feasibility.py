"""What a Polish fine-tuning of Cohere Transcribe 2 has to work with. Nothing is trained here.

    python scripts/finetuning_feasibility.py memory OUT.json          size of adapters, memory
    python scripts/finetuning_feasibility.py data OUT.json            public short Polish speech
    python scripts/finetuning_feasibility.py run PART PARTS OUT.jsonl the 2B model and Nano
    python scripts/finetuning_feasibility.py prepare PART PARTS OUT.jsonl  other preparations
    python scripts/finetuning_feasibility.py compare FOLDER OUT.json

Method and rule: docs/polish-finetuning-feasibility.md. Texts stay in the artifact of the run.
"""

from __future__ import annotations

import gc
import io
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

Row = dict[str, Any]
RATE = 16_000
MODELS = {
    "2B": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0"),
}
# Linear layers of attention and feed-forward. Not the convolutions, and not the alignment head.
# The rule of the product, only the speech without its silence, a fixed loudness, and both.
PREPARATIONS = ("product", "speech only", "louder", "both")
PARTS = {
    "decoder": r".*\bdecoder\.layers\..*\.(q|k|v|o|gate|up|down)_proj",
    "encoder and decoder": r".*\b(encoder|decoder)\.layers\..*\.(q|k|v|o|gate|up|down)_proj",
}
VIDEOS = ("espnet/yodas-granary", "969944574ea3f37890beaf67ea651e160cfaf043")
VIDEO_FILES = "data/pl000/asr_only/"
ASSISTANT = ("AmazonScience/massive", "ed58ac423a2f4121720918bf5301577edce4ffd3")
# General words for a device, not taken from the mistakes of any model.
COMMAND_WORDS = (
    "włącz",
    "wyłącz",
    "otwórz",
    "zamknij",
    "zadzwoń",
    "wyślij",
    "usuń",
    "dodaj",
    "pokaż",
    "znajdź",
    "ustaw",
    "zatrzymaj",
    "odtwórz",
    "przypomnij",
    "sprawdź",
    "powiedz",
    "zapisz",
    "anuluj",
    "uruchom",
    "graj",
)
# What Whisper is known to write for music and silence at the end of a video.
INVENTED = ("dzięki za oglądanie", "dziękuję za oglądanie", "napisy stworzone", "amara org")
SEED = 26


def add_adapter(model: Any, targets: str, rank: int = 16) -> Any:
    """LoRA on a frozen model. The running statistics of BatchNorm are frozen as well."""
    from peft import LoraConfig, get_peft_model

    adapted = get_peft_model(
        model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=targets)
    )
    adapted.train()
    freeze_statistics(adapted)
    return adapted


def freeze_statistics(model: Any) -> None:
    """They are no weights, so an adapter file would not contain a change of them."""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.eval()


def _configuration(name: str) -> Any:
    from transformers import AutoConfig

    repository, revision = MODELS[name]
    return AutoConfig.from_pretrained(repository, revision=revision, trust_remote_code=False)


def batch(config: Any, recordings: int, seconds: float, tokens: int, dtype: Any) -> dict[str, Any]:
    """Noise and random words of the right size."""
    import torch

    frames = int(seconds * 100)
    labels = torch.randint(5, config.vocab_size, (recordings, tokens))
    return {
        "input_features": torch.randn(recordings, frames, 128, dtype=dtype),
        "attention_mask": torch.ones(recordings, frames, dtype=torch.long),
        "decoder_input_ids": labels.clone(),
        "labels": labels,
    }


def _kept_for_backward(model: Any, inputs: dict[str, Any]) -> int:
    """Bytes that a training step has to keep, besides the weights."""
    import torch

    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    kept: dict[int, int] = {}
    alive = []

    def pack(tensor: Any) -> Any:
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in weights:
            kept[storage.data_ptr()] = storage.nbytes()
            alive.append(tensor)  # an address must not be used twice
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        model(**inputs)
    return sum(kept.values())


def memory(output: Path) -> None:
    """The architecture without its weights: sizes are exact, the texts would be nonsense."""
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration

    result: Row = {}
    for name in MODELS:
        config = _configuration(name)
        for part, targets in PARTS.items():
            with torch.device("meta"):
                model = CohereAsrV2ForConditionalGeneration(config).to(torch.bfloat16)
            total = sum(p.numel() for p in model.parameters())
            adapted = add_adapter(model.to_empty(device="cpu"), targets)
            trained = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
            row: Row = {"parameters": total, "trained": trained}
            row["weights_gb"] = 2 * total / 1e9
            row["optimizer_and_gradients_gb"] = 16 * trained / 1e9  # FP32: weight, gradient, Adam
            for recordings, seconds in ((1, 10), (8, 3), (1, 30)):
                inputs = batch(config, recordings, seconds, int(4 * seconds) + 10, torch.bfloat16)
                key = f"{recordings} x {seconds} s"
                row[key] = _kept_for_backward(adapted, inputs) / 1e9
            result[f"{name}, {part}"] = row
            print(name, part, json.dumps(row), flush=True)
            del model, adapted
            gc.collect()
    _write(output, result)


def _words(text: str) -> str:
    from polyglotspeech.languages import Language
    from polyglotspeech.text import normalize

    return normalize(text, Language.POLISH)


def videos() -> list[Row]:
    """Text and length of every short recording, without the sound."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    repository, revision = VIDEOS
    files = HfFileSystem()
    rows: list[Row] = []
    for path in sorted(files.glob(f"datasets/{repository}@{revision}/{VIDEO_FILES}*.parquet")):
        with files.open(path, "rb") as stream:
            table = pq.read_table(stream, columns=["duration", "text", "original_audio_id"])
        for number, row in enumerate(table.to_pylist()):
            row |= {"file": path, "row": number, "words": _words(row["text"] or "")}
            rows.append(row)
    return rows


def useful(rows: list[Row], per_video: int = 20, per_text: int = 5) -> list[Row]:
    """Spoken sentences of many videos: no number, no known invention, nothing too fast or slow."""
    order = np.random.default_rng(SEED).permutation(len(rows))
    of_video: Counter[str] = Counter()
    of_text: Counter[str] = Counter()
    kept = []
    for place in order:
        row = rows[place]
        words, seconds = row["words"].split(), row["duration"]
        if not words or not 0.4 <= seconds <= 30 or not 0.5 <= len(words) / seconds <= 5:
            continue
        if re.search(r"\d", row["words"]) or any(text in row["words"] for text in INVENTED):
            continue
        video = row["original_audio_id"]
        if of_video[video] >= per_video or of_text[row["words"]] >= per_text:
            continue
        of_video[video] += 1
        of_text[row["words"]] += 1
        kept.append(row)
    return kept


def _describe(rows: list[Row]) -> Row:
    seconds = np.array([row["duration"] for row in rows])
    sizes = np.array([len(row["words"].split()) for row in rows])
    of_video = Counter(row["original_audio_id"] for row in rows)
    present = Counter(word for row in rows for word in set(row["words"].split()))
    return {
        "recordings": len(rows),
        "hours": round(float(seconds.sum()) / 3600, 2),
        "seconds_median_95": [round(float(x), 2) for x in np.quantile(seconds, [0.5, 0.95])],
        "one_to_three_words": int(np.sum((sizes >= 1) & (sizes <= 3))),
        "hours_one_to_three_words": round(float(seconds[sizes <= 3].sum()) / 3600, 2),
        "videos": len(of_video),
        "largest_video_percent": round(100 * of_video.most_common(1)[0][1] / len(rows), 1),
        "different_texts": len({row["words"] for row in rows}),
        "command_words": {word: present[word] for word in COMMAND_WORDS},
    }


def data(output: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = videos()
    invented = sum(any(text in row["words"] for text in INVENTED) for row in rows)
    result: Row = {"all": _describe(rows), "invented": invented}
    result["selected"] = _describe(useful(rows))
    texts = {}
    for part in ("train", "validation"):  # the test part stays closed
        repository, revision = ASSISTANT
        path = hf_hub_download(
            repository, f"pl-PL/{part}/0000.parquet", repo_type="dataset", revision=revision
        )
        texts[part] = [_words(text) for text in pq.read_table(path)["utt"].to_pylist()]
    known = set(texts["validation"])
    new = [text for text in dict.fromkeys(texts["train"]) if text and text not in known]
    short = [text for text in new if len(text.split()) <= 3]
    present = Counter(word for text in new for word in set(text.split()))
    result["assistant_texts"] = {
        "train": len(texts["train"]),
        "different_and_not_in_validation": len(new),
        "one_to_three_words": len(short),
        "command_words": {word: present[word] for word in COMMAND_WORDS},
    }
    _write(output, result)


def _commands() -> list[Row]:
    """All 360 short commands, and 240 longer ones."""
    import short_commands_study as study

    limit, study.SHORT_WORDS = study.SHORT_WORDS, 99
    everything = study.commands()
    short = [c | {"set": "short"} for c in everything if len(c["said"].split()) <= limit]
    longer = [c | {"set": "longer"} for c in everything if len(c["said"].split()) > limit]
    order = np.random.default_rng(SEED).permutation(len(longer))[:240]
    return short + [longer[place] for place in order]


def _video_sample() -> list[Row]:
    """240 recordings, at most two of a video. Their texts were written by a machine."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from polyglotspeech.pipeline.audio import AudioLimits, read_recording

    chosen: dict[str, list[Row]] = defaultdict(list)
    for row in useful(videos(), per_video=2)[:240]:
        chosen[row["file"]].append(row)
    found = []
    for path, rows in chosen.items():
        wanted = {row["row"]: row for row in rows}
        with HfFileSystem().open(path, "rb") as stream:
            file, start = pq.ParquetFile(stream), 0
            for group in range(file.num_row_groups):
                size = file.metadata.row_group(group).num_rows
                places = [n for n in wanted if start <= n < start + size]
                if places:
                    sounds = file.read_row_group(group, columns=["audio"])["audio"]
                    for n in places:
                        row = wanted[n]
                        audio = read_recording(
                            sounds[n - start].as_py()["bytes"], AudioLimits(max_seconds=60)
                        )
                        common = {"name": f"video-{path[-12:-8]}-{n}", "set": "videos"}
                        found.append(
                            common
                            | {"speaker": row["original_audio_id"], "said": row["text"]}
                            | {"audio": audio}
                        )
                start += size
    return sorted(found, key=lambda row: str(row["name"]))


def prepare(part: int, parts: int, output: Path) -> None:
    """Both models on the commands with every preparation: what helps without any training?"""
    from dataclasses import replace

    from polyglotspeech.asr.cohere import CohereTranscriber
    from polyglotspeech.asr.whisper import ModelSpec
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SpeechPipeline,
    )
    from polyglotspeech.pipeline.speech import at_level

    recordings = _commands()[part::parts]
    rows = [
        {key: row[key] for key in ("name", "set", "speaker")}
        | {"said": _words(row["said"]), "texts": {}}
        for row in recordings
    ]
    settings = DETECTION_SETTINGS[DetectionMode.ANSWERS]
    usual = SileroDetector.load(settings)
    speech_only = SileroDetector.load(replace(settings, short_seconds=60.0))
    for name, (repository, revision) in MODELS.items():
        model = CohereTranscriber.from_pretrained(ModelSpec(repository, revision), device="cpu")
        for preparation in PREPARATIONS:
            detector = speech_only if preparation in ("speech only", "both") else usual
            product = SpeechPipeline(model, detector)
            for row, recording in zip(rows, recordings, strict=True):
                audio = recording["audio"]
                if preparation in ("louder", "both"):
                    audio = at_level(audio, -20.0)
                text = product.transcribe(_encoded(audio), Language.POLISH).text
                row["texts"][f"{name}, {preparation}"] = _words(text)
        del model, product
        gc.collect()
    _write_rows(output, rows)


def _encoded(audio: Any) -> bytes:
    import soundfile as sf

    file = io.BytesIO()
    sf.write(file, audio, RATE, format="WAV", subtype="PCM_16")
    return file.getvalue()


def _write_rows(output: Path, rows: list[Row]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    output.write_text("".join(lines), encoding="utf-8")


def _read_rows(folder: Path, kind: str) -> list[Row]:
    return [
        json.loads(line)
        for path in sorted(folder.rglob(f"{kind}/*.jsonl"))
        for line in path.read_text("utf-8").splitlines()
    ]


def run(part: int, parts: int, output: Path) -> None:
    from polyglotspeech.asr.cohere import CohereTranscriber
    from polyglotspeech.asr.whisper import ModelSpec
    from polyglotspeech.languages import Language
    from polyglotspeech.pipeline import (
        DETECTION_SETTINGS,
        DetectionMode,
        SileroDetector,
        SpeechPipeline,
    )

    recordings = (_commands() + _video_sample())[part::parts]
    detector = SileroDetector.load(DETECTION_SETTINGS[DetectionMode.ANSWERS])
    rows = [
        {key: row[key] for key in ("name", "set", "speaker")}
        | {"said": _words(row["said"]), "seconds": row["audio"].size / RATE}
        | {"texts": {}, "time": {}}
        for row in recordings
    ]
    for name, (repository, revision) in MODELS.items():
        model = CohereTranscriber.from_pretrained(ModelSpec(repository, revision), device="cpu")
        product = SpeechPipeline(model, detector)
        for row, recording in zip(rows, recordings, strict=True):
            file = _encoded(recording["audio"])
            started = time.perf_counter()
            text = product.transcribe(file, Language.POLISH).text
            row["time"][name] = time.perf_counter() - started
            row["texts"][name] = _words(text)
        del model, product
        gc.collect()
    _write_rows(output, rows)


def compare(folder: Path, output: Path) -> None:
    import short_commands_study as study

    rows = _read_rows(folder, "rows")

    def errors(row: Row, name: str) -> int:
        return sum(n for *_, n in study.mistakes(row["said"], row["texts"][name]))

    result: Row = {}
    sets = {"short": ["short"], "longer": ["longer"], "videos": ["videos"]}
    for label, members in (sets | {"commands": ["short", "longer"]}).items():
        chosen = [row for row in rows if row["set"] in members and row["said"]]
        words = sum(len(row["said"].split()) for row in chosen)
        summary: Row = {"recordings": len(chosen), "words": words}
        for name in MODELS:
            times = np.array([row["time"][name] for row in chosen])
            summary[name] = {
                "wer": round(100 * sum(errors(row, name) for row in chosen) / words, 2),
                "right": sum(row["said"] == row["texts"][name] for row in chosen),
                "empty": sum(not row["texts"][name] for row in chosen),
                "seconds_median_95": [round(float(x), 2) for x in np.quantile(times, [0.5, 0.95])],
            }
        summary["nano_minus_2B"] = study.drawn_over_speakers(
            chosen,
            lambda r: errors(r, "nano") - errors(r, "2B"),
            lambda r: len(r["said"].split()),
        )
        summary["both_agree"] = sum(r["texts"]["2B"] == r["texts"]["nano"] for r in chosen)
        summary["both_agree_against_the_text"] = sum(
            r["texts"]["2B"] == r["texts"]["nano"] != r["said"] for r in chosen
        )
        result[label] = summary

    prepared = _read_rows(folder, "prepared")
    for label, members in {"short": ["short"], "commands": ["short", "longer"]}.items():
        chosen = [row for row in prepared if row["set"] in members]
        words = sum(len(row["said"].split()) for row in chosen)
        table: Row = {}
        for name in MODELS:
            for preparation in PREPARATIONS:
                key = f"{name}, {preparation}"
                table[key] = {
                    "wer": round(100 * sum(errors(row, key) for row in chosen) / words, 2),
                    "right": sum(row["said"] == row["texts"][key] for row in chosen),
                    "empty": sum(not row["texts"][key] for row in chosen),
                    "minus_2B_product": study.drawn_over_speakers(
                        chosen,
                        lambda r, k=key: errors(r, k) - errors(r, "2B, product"),
                        lambda r: len(r["said"].split()),
                    ),
                }
        result[f"{label}, prepared"] = table
    _write(output, result)


def _write(output: Path, result: Row) -> None:
    print("RESULT", json.dumps(result, ensure_ascii=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    task, *rest = sys.argv[1:]
    if task in ("run", "prepare"):
        {"run": run, "prepare": prepare}[task](int(rest[0]), int(rest[1]), Path(rest[2]))
    elif task == "compare":
        compare(Path(rest[0]), Path(rest[1]))
    else:
        {"memory": memory, "data": data}[task](Path(rest[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
