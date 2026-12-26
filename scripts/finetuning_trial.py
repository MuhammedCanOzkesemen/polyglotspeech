"""Does the training of Nano fit on this GPU, how fast is it, and does it do what it should?

A few steps on public recordings, then everything is thrown away. Limits, fixed before the run:
docs/nano-finetuning-preparation.md.

    python scripts/finetuning_trial.py RESULT.json              on a T4, about 30 minutes
    python scripts/finetuning_trial.py RESULT.json --rehearsal  the same way on a CPU, smaller
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from polyglotspeech.asr.cohere import COHERE_MODELS, CohereTranscriber
from polyglotspeech.data.videos import read_texts, useful, with_sound
from polyglotspeech.languages import Language
from polyglotspeech.pipeline.speech import at_level
from polyglotspeech.text import normalize
from polyglotspeech.train.cohere import (
    LORA_TARGETS,
    NANO,
    add_adapter,
    freeze_statistics,
    training_inputs,
)

Row = dict[str, Any]
RATE = 16_000
POLISH = Language.POLISH
CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"
SIZES = {"16 x 3 s": (16, 3), "8 x 12 s": (8, 12), "4 x 28 s": (4, 28)}
SMALL_SIZES = {"2 x 3 s": (2, 3), "1 x 12 s": (1, 12)}
# Hours of docs/polish-finetuning-feasibility.md, sections 5 and 7.
SHORT_HOURS, LONG_HOURS, PASSES = 14.9, 24.4, 2


def done(started: float) -> float:
    if CUDA:
        torch.cuda.synchronize()
    return time.perf_counter() - started


def fresh_peak() -> None:
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak() -> float | None:
    """The most that PyTorch held, with its reserve: this is what has to fit."""
    return round(torch.cuda.max_memory_reserved() / 1e9, 2) if CUDA else None


def joined(rows: list[Row], count: int, seconds: float) -> tuple[list[Any], list[str]]:
    """Recordings of nearly ``seconds``, put together from short ones."""
    audios, texts, place = [], [], 0
    while len(audios) < count:
        parts: list[Any] = []
        words: list[str] = []
        while True:
            row = rows[place % len(rows)]
            if parts and sum(p.size for p in parts) + row["audio"].size > seconds * RATE:
                break
            parts.append(row["audio"][: int(seconds * RATE)])
            words.append(row["text"])
            place += 1
        audios.append(np.concatenate(parts))
        texts.append(" ".join(words))
    return audios, texts


class Steps:
    """Training steps as in the real run: 32-bit weights, FP16 calculation on a GPU."""

    def __init__(self, model: Any, rate: float) -> None:
        self.model = model
        self.learned = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.learned, lr=rate)
        self.scaler = torch.amp.GradScaler("cuda", enabled=CUDA)
        self.skipped = 0

    def step(self, inputs: Any) -> float:
        with torch.autocast("cuda", dtype=torch.float16) if CUDA else contextlib.nullcontext():
            loss = self.model(**inputs).loss
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.learned, 1.0)
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.skipped += self.scaler.get_scale() < before
        self.optimizer.zero_grad(set_to_none=True)
        return float(loss.detach())


def write(model: Any, processor: Any, audios: list[Any]) -> list[str]:
    """Texts of a model with or without an adapter."""
    model.eval()
    inputs = processor.apply_transcription_request(audios, language=POLISH.value).to(DEVICE)
    with torch.inference_mode():
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=100)
    index = inputs["audio_chunk_index"]
    texts = processor.decode(tokens, skip_special_tokens=True, audio_chunk_index=index)
    return [normalize(text, POLISH) for text in texts]


def outputs(model: Any, inputs: Any) -> Any:
    model.eval()
    with torch.inference_mode():
        return model(**inputs).logits.float().cpu()


def statistics(model: Any) -> list[Any]:
    return [b.clone().cpu() for name, b in model.named_buffers() if "running_" in name]


def train_a_little(rows: list[Row], rehearsal: bool) -> Row:
    from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

    source: Row = {"revision": NANO.revision, "trust_remote_code": False}
    processor = CohereAsrV2Processor.from_pretrained(NANO.repo_id, **source)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        NANO.repo_id, dtype=torch.float32, use_safetensors=True, use_kernels=False, **source
    ).to(DEVICE)

    def inputs(audios: list[Any], texts: list[str]) -> Any:
        return training_inputs(processor, audios, texts, POLISH).to(DEVICE)

    known = [row for row in rows if 1 <= row["audio"].size / RATE <= 4][: 4 if rehearsal else 8]
    sounds, texts = [row["audio"] for row in known], [row["text"] for row in known]
    wanted = [normalize(text, POLISH) for text in texts]
    check = inputs(sounds, texts)
    original, untouched = outputs(model, check), statistics(model)
    result: Row = {"right_before": sum(map(str.__eq__, write(model, processor, sounds), wanted))}

    model = add_adapter(model, LORA_TARGETS["encoder and decoder"])
    result["trained_numbers"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result["sizes"] = {}
    for name, (count, seconds) in (SMALL_SIZES if rehearsal else SIZES).items():
        batch = inputs(*joined(rows, count, seconds))
        training = Steps(model, 5e-5)
        fresh_peak()
        losses = [training.step(batch) for _ in range(2)]  # the first ones are slower
        started = time.perf_counter()
        more = 2 if rehearsal else 10
        losses += [training.step(batch) for _ in range(more)]
        spent = done(started) / more
        speech = float(batch["attention_mask"].sum()) / 100
        result["sizes"][name] = {
            "peak_gb": peak(),
            "seconds_per_step": round(spent, 3),
            "speech_seconds_per_second": round(speech / spent, 1),
            "losses": [round(loss, 3) for loss in losses],
            "skipped": training.skipped,
        }
        print(name, json.dumps(result["sizes"][name]), flush=True)

    # By heart: labels, gradients and optimiser work together only if this succeeds.
    training = Steps(model, 1e-3)
    losses = [training.step(check) for _ in range(40 if rehearsal else 80)]
    result["by_heart"] = {
        "recordings": len(known),
        "loss": [round(losses[0], 4), round(losses[-1], 4)],
        "right": sum(map(str.__eq__, write(model, processor, sounds), wanted)),
    }
    print("by heart", json.dumps(result["by_heart"]), flush=True)

    adapted, texts_adapted = outputs(model, check), write(model, processor, sounds)
    with model.disable_adapter():
        without = outputs(model, check)
    result["original_difference"] = float((without - original).abs().max())
    now = statistics(model)
    result["statistics_unchanged"] = bool(untouched) and all(map(torch.equal, untouched, now))
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        result["adapter_mb"] = round(sum(p.stat().st_size for p in Path(folder).iterdir()) / 1e6, 1)
    merged = model.merge_and_unload()
    result["merged_difference"] = float((outputs(merged, check) - adapted).abs().max())
    result["merged_same_texts"] = write(merged, processor, sounds) == texts_adapted

    batch_of = 4 if rehearsal else 16
    started = time.perf_counter()
    write(merged, processor, [row["audio"] for row in rows[:batch_of]])
    result["nano_texts_per_second"] = round(batch_of / done(started), 1)
    freeze_statistics(merged)
    return result


def label_a_little(rows: list[Row], rehearsal: bool) -> Row:
    """Speed of the 2B model, which writes the labels."""
    fresh_peak()
    teacher = CohereTranscriber.from_pretrained(COHERE_MODELS["cohere-transcribe-2"], DEVICE)
    result: Row = {}
    plans = {"short": (2, 1, 3) if rehearsal else (16, 6, 3)}
    plans["long"] = (1, 1, 12) if rehearsal else (8, 4, 12)
    for name, (count, batches, seconds) in plans.items():
        audios, _ = joined(rows, count * batches, seconds)
        teacher.recognize(audios[:1], POLISH)
        started = time.perf_counter()
        for start in range(0, len(audios), count):
            teacher.recognize(audios[start : start + count], POLISH)
        speech = sum(audio.size for audio in audios) / RATE
        result[name] = round(speech / done(started), 1)
    return {"speech_seconds_per_second": result, "peak_gb": peak()}


def judge(result: Row) -> dict[str, bool]:
    """The limits of docs/nano-finetuning-preparation.md."""
    sizes, heart = result["training"]["sizes"].values(), result["training"]["by_heart"]
    memory = [size["peak_gb"] for size in sizes] + [result["labels"]["peak_gb"]]
    numbers = all(math.isfinite(loss) for size in sizes for loss in size["losses"])
    training = result["training"]
    return {
        "memory at most 13 GB": all(gb is not None and gb <= 13 for gb in memory),
        "losses are numbers, at most 3 steps skipped": numbers
        and all(size["skipped"] <= 3 for size in sizes),
        "learns by heart": heart["loss"][1] <= 0.1 * heart["loss"][0]
        and heart["right"] >= heart["recordings"] - 1,
        "merged model is the same": training["merged_same_texts"]
        and training["merged_difference"] <= 0.05,
        "original stays": training["original_difference"] <= 1e-4
        and training["statistics_unchanged"],
        "labels and training at most 10 hours": result["projected_hours"]["together"] <= 10,
    }


def project(result: Row) -> dict[str, float]:
    speeds = [s["speech_seconds_per_second"] for s in result["training"]["sizes"].values()]
    writing = result["labels"]["speech_seconds_per_second"]
    labels = SHORT_HOURS / writing["short"] + LONG_HOURS / writing["long"]
    training = PASSES * (SHORT_HOURS / speeds[0] + LONG_HOURS / speeds[1])
    hours = {"labels": labels, "training": training, "together": labels + training}
    return {name: round(value, 2) for name, value in hours.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rehearsal", action="store_true")
    arguments = parser.parse_args()
    if arguments.rehearsal == CUDA:
        parser.error("The trial needs a GPU, the rehearsal must not have one")
    torch.manual_seed(26)

    started = time.perf_counter()
    rows = with_sound(useful(read_texts(first=1))[:200])
    rows = [row | {"audio": at_level(row["audio"], -20.0)} for row in rows]
    result: Row = {"device": torch.cuda.get_device_name(0) if CUDA else "cpu"}
    result["torch"] = torch.__version__
    result["training"] = train_a_little(rows, arguments.rehearsal)
    result["labels"] = label_a_little(rows, arguments.rehearsal)
    result["projected_hours"] = project(result)
    result["limits"] = judge(result)
    result["minutes"] = round((time.perf_counter() - started) / 60, 1)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(result))
    # A CPU can judge neither the memory nor the time of a GPU.
    of_gpu = ("memory", "labels and training") if arguments.rehearsal else ()
    missed = [name for name, met in result["limits"].items() if not met]
    return int(arguments.rehearsal and any(not name.startswith(of_gpu) for name in missed))


if __name__ == "__main__":
    raise SystemExit(main())
